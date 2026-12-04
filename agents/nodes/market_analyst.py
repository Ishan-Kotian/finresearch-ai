import time

from uuid import uuid4

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from research.entities import extract_tickers

from market.tools.factory import (
    build_market_tool_registry,
)

from agents.market_state import MarketAgentState

from agents.market_schemas import (
    MarketResearchResponse,
    MarketAgentTelemetry,
    MarketAgentStatus,
)

from agents.market_security_schemas import (
    MarketSecurityContext,
    MarketSecuritySession,
)

from agents.market_argument_resolver import (
    MarketArgumentResolver,
)

from agents.tools.market_guard import MarketToolGuard

from agents.market_evidence import (
    render_market_evidence,
)


class MarketIntelligenceAgent:

    def __init__(self, registry=None):

        self.registry = (
            registry
            if registry is not None
            else build_market_tool_registry()
        )

        self.resolver = MarketArgumentResolver(
            self.registry
        )

        self.guard = MarketToolGuard(
            self.registry
        )

        self.graph = self.build_graph()

    def validate_request(self, state):

        request = state["request"]

        explicit = list(request.tickers)

        inferred = list(
            dict.fromkeys(
                extract_tickers(request.question)
            )
        )

        if explicit and inferred:

            if not set(inferred).issubset(explicit):

                return {
                    "status": "blocked",
                    "warnings": [
                        "Question conflicts with "
                        "authorized company scope"
                    ],
                }

        tickers = explicit or inferred

        if not tickers:

            return {
                "status": "clarification_required",
                "warnings": [
                    "Specify at least one company"
                ],
            }

        try:

            context = MarketSecurityContext(
                request_id=state["request_id"],
                as_of=request.as_of,
                tickers=tuple(tickers),
            )

        except Exception:

            return {
                "status": "blocked",
                "warnings": [
                    "Invalid market security context"
                ],
            }

        return {
            "context": context,
            "session": MarketSecuritySession(
                context=context
            ),
            "status": "validated",
        }

    def resolve_arguments(self, state):

        started = time.perf_counter()

        resolved = self.resolver.resolve(
            state["request"].question,
            state["context"],
        )

        latency = (
            time.perf_counter() - started
        ) * 1000

        return {
            "resolved": resolved,
            "resolver_latency_ms": latency,
            "status": (
                "resolved"
                if resolved.resolved
                else "clarification_required"
            ),
            "warnings": resolved.warnings,
        }

    def execute_tool(self, state):

        resolved = state["resolved"]

        session = state["session"]

        execution = self.guard.execute(
            resolved.tool_name,
            resolved.arguments,
            session,
        )

        status_map = {
            "success": "success",
            "partial": "partial",
            "blocked": "blocked",
            "unavailable": "unavailable",
            "error": "failed",
            "failed": "failed",
        }

        return {
            "execution": execution,
            "session": session,
            "status": status_map.get(
                execution.status,
                "failed",
            ),
            "warnings": execution.warnings,
        }

    def finalize(self, state):

        request = state["request"]

        context = state.get("context")

        session = state.get("session")

        resolved = state.get("resolved")

        execution = state.get("execution")

        status = state.get("status", "failed")

        answer = ""

        sources = []

        limitations = []

        warnings = state.get("warnings", [])

        if execution is not None:

            limitations = execution.limitations

        if (
            execution is not None
            and status in {"success", "partial"}
            and execution.data
        ):

            answer = render_market_evidence(
                execution.tool_name,
                execution.data,
                limitations,
            )

            sources = [{
                "source_type": "local_market_dataset",
                "dataset": "validated_market_prices",
                "tool_name": execution.tool_name,
                "as_of": request.as_of.isoformat(),
                "independently_verified": False,
            }]

        else:

            answer = (
                "Market research could not be completed."
            )

            if warnings:

                answer += "\n" + "\n".join(warnings)

        telemetry = MarketAgentTelemetry(
            model_calls=0,
            resolver_latency_ms=state.get(
                "resolver_latency_ms", 0
            ),
            tool_latency_ms=(
                execution.latency_ms
                if execution else 0
            ),
            attempted_calls=(
                session.attempted_calls
                if session else 0
            ),
            executed_calls=(
                session.executed_calls
                if session else 0
            ),
            blocked_calls=(
                session.blocked_calls
                if session else 0
            ),
            duplicate_calls=(
                session.duplicate_calls
                if session else 0
            ),
            payload_bytes=(
                execution.payload_bytes
                if execution else 0
            ),
            total_latency_ms=(
                time.perf_counter()
                - state["started_at"]
            ) * 1000,
        )

        response = MarketResearchResponse(
            request_id=state["request_id"],
            question=request.question,
            tickers=(
                list(context.tickers)
                if context
                else list(request.tickers)
            ),
            as_of=request.as_of,
            status=MarketAgentStatus(status),
            answer=answer,
            selected_tool=(
                resolved.tool_name
                if resolved else None
            ),
            arguments=(
                resolved.arguments
                if resolved else {}
            ),
            execution=execution,
            sources=sources,
            warnings=warnings,
            limitations=limitations,
            telemetry=telemetry,
        )

        return {"response": response}

    def build_graph(self):

        graph = StateGraph(MarketAgentState)

        graph.add_node(
            "validate_request",
            self.validate_request,
        )

        graph.add_node(
            "resolve_arguments",
            self.resolve_arguments,
        )

        graph.add_node(
            "execute_tool",
            self.execute_tool,
        )

        graph.add_node(
            "finalize",
            self.finalize,
        )

        graph.add_edge(
            START,
            "validate_request",
        )

        graph.add_conditional_edges(
            "validate_request",
            lambda state: (
                "resolve"
                if state["status"] == "validated"
                else "finish"
            ),
            {
                "resolve": "resolve_arguments",
                "finish": "finalize",
            },
        )

        graph.add_conditional_edges(
            "resolve_arguments",
            lambda state: (
                "execute"
                if state["status"] == "resolved"
                else "finish"
            ),
            {
                "execute": "execute_tool",
                "finish": "finalize",
            },
        )

        graph.add_edge(
            "execute_tool",
            "finalize",
        )

        graph.add_edge("finalize", END)

        return graph.compile()

    def research(self, request):

        started = time.perf_counter()

        request_id = str(uuid4())

        try:

            result = self.graph.invoke({
                "request_id": request_id,
                "request": request,
                "started_at": started,
                "warnings": [],
            })

            return result["response"]

        except Exception:

            return MarketResearchResponse(
                request_id=request_id,
                question=request.question,
                tickers=list(request.tickers),
                as_of=request.as_of,
                status=MarketAgentStatus.FAILED,
                answer="Market agent execution failed.",
                warnings=[
                    "Unexpected orchestration failure"
                ],
                telemetry=MarketAgentTelemetry(
                    total_latency_ms=(
                        time.perf_counter() - started
                    ) * 1000
                ),
            )
