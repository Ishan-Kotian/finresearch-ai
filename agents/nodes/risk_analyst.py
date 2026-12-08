import time

from uuid import uuid4

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from research.entities import extract_tickers

from agents.risk_state import RiskAgentState

from agents.risk_schemas import (
    RiskAgentRequest,
    RiskAgentResponse,
    RiskAgentTelemetry,
)

from agents.risk_settings import (
    MAX_RISK_ENGINE_CALLS,
    RISK_AGENT_LIMITATIONS,
)

from agents.tools.risk_router import (
    select_engine,
)

from agents.tools.risk_executor import (
    RiskExecutor,
)

from agents.tools.risk_output_guard import (
    validate_risk_output,
)

from agents.risk_evidence import (
    render_risk_report,
)


class RiskIntelligenceAgent:

    def __init__(self, executor=None):

        self.executor = (
            executor
            if executor is not None
            else RiskExecutor()
        )

        self.graph = self.build_graph()

    def validate_request(self, state):

        request = RiskAgentRequest.model_validate(
            state["request"].model_dump()
        )

        inferred = set(
            extract_tickers(request.question)
        )

        authorized = set(request.tickers)

        if inferred and not inferred.issubset(
            authorized
        ):

            return {
                "status": "blocked",
                "warnings": [
                    "Question contains a company "
                    "outside the structured scope"
                ],
            }

        return {
            "request": request,
            "status": "ready",
        }

    def route_request(self, state):

        return {
            "selected_engine": select_engine(
                state["request"].intent
            ),
        }

    def execute_engine(self, state):

        if state.get(
            "engine_calls",
            0,
        ) >= MAX_RISK_ENGINE_CALLS:

            return {
                "status": "blocked",
                "warnings": [
                    "Engine call budget exceeded"
                ],
            }

        started = time.perf_counter()

        try:

            result = self.executor.execute(
                state["selected_engine"],
                state["request"],
            )

            return {
                "raw_result": result,
                "engine_calls": 1,
                "engine_latency_ms": (
                    time.perf_counter() - started
                ) * 1000,
                "status": "executed",
            }

        except Exception as error:

            return {
                "engine_calls": 1,
                "engine_latency_ms": (
                    time.perf_counter() - started
                ) * 1000,
                "status": "failed",
                "warnings": [
                    "Risk engine execution failed: "
                    + type(error).__name__
                ],
            }

    def validate_output(self, state):

        try:

            status, payload, size = (
                validate_risk_output(
                    state["selected_engine"],
                    state["raw_result"],
                    state["request"],
                )
            )

            warnings = payload.get(
                "warnings",
                [],
            )

            limitations = list(
                dict.fromkeys([
                    *RISK_AGENT_LIMITATIONS,
                    *payload.get(
                        "limitations",
                        [],
                    ),
                ])
            )

            accepted = status in {
                "success",
                "partial",
            }

            return {
                "status": status,
                "data": (
                    payload if accepted else {}
                ),
                "warnings": warnings,
                "limitations": limitations,
                "payload_bytes": (
                    size if accepted else 0
                ),
                "validation_performed": True,
            }

        except Exception:

            return {
                "status": "blocked",
                "data": {},
                "validation_performed": True,
                "warnings": [
                    "Risk output integrity "
                    "validation failed"
                ],
            }

    def finalize(self, state):

        status = state.get(
            "status",
            "failed",
        )

        accepted = status in {
            "success",
            "partial",
        }

        data = (
            state.get("data", {})
            if accepted else {}
        )

        if accepted:

            answer = render_risk_report(
                state["selected_engine"],
                data,
                state["request"],
            )

        else:

            answer = (
                "Risk research result withheld. "
                + " ".join(
                    state.get("warnings", [])
                )
            )

        telemetry = RiskAgentTelemetry(
            engine_calls=state.get(
                "engine_calls",
                0,
            ),
            routing_model_calls=0,
            engine_latency_ms=state.get(
                "engine_latency_ms",
                0,
            ),
            total_latency_ms=(
                time.perf_counter()
                - state["started_at"]
            ) * 1000,
            payload_bytes=state.get(
                "payload_bytes",
                0,
            ),
            validation_performed=state.get(
                "validation_performed",
                False,
            ),
        )

        response = RiskAgentResponse(
            request_id=state["request_id"],
            request=state["request"],
            status=status,
            selected_engine=state.get(
                "selected_engine"
            ),
            answer=answer,
            data=data,
            warnings=state.get(
                "warnings",
                [],
            ),
            limitations=state.get(
                "limitations",
                list(RISK_AGENT_LIMITATIONS),
            ),
            telemetry=telemetry,
        )

        return {"response": response}

    def build_graph(self):

        graph = StateGraph(RiskAgentState)

        graph.add_node(
            "validate_request",
            self.validate_request,
        )

        graph.add_node(
            "route_request",
            self.route_request,
        )

        graph.add_node(
            "execute_engine",
            self.execute_engine,
        )

        graph.add_node(
            "validate_output",
            self.validate_output,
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
                "route"
                if state["status"] == "ready"
                else "finish"
            ),
            {
                "route": "route_request",
                "finish": "finalize",
            },
        )

        graph.add_edge(
            "route_request",
            "execute_engine",
        )

        graph.add_conditional_edges(
            "execute_engine",
            lambda state: (
                "validate"
                if state["status"] == "executed"
                else "finish"
            ),
            {
                "validate": "validate_output",
                "finish": "finalize",
            },
        )

        graph.add_edge(
            "validate_output",
            "finalize",
        )

        graph.add_edge(
            "finalize",
            END,
        )

        return graph.compile()

    def research(self, request):

        request = RiskAgentRequest.model_validate(
            request.model_dump()
        )

        request_id = str(uuid4())

        started = time.perf_counter()

        try:

            state = self.graph.invoke(
                {
                    "request_id": request_id,
                    "request": request,
                    "started_at": started,
                    "engine_calls": 0,
                    "warnings": [],
                    "validation_performed": False,
                },
                config={
                    "recursion_limit": 12,
                },
            )

            return state["response"]

        except Exception as error:

            return RiskAgentResponse(
                request_id=request_id,
                request=request,
                status="failed",
                answer="Risk agent execution failed.",
                warnings=[
                    type(error).__name__
                ],
                telemetry=RiskAgentTelemetry(
                    total_latency_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )
