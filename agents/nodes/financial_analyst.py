import json
import time

from uuid import uuid4

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from financial.tools.registry import (
    FinancialToolRegistry,
)

from research.entities import extract_tickers

from research.token_budget import FinancialTokenCounter

from agents.llm import create_agent_llm

from agents.tools.financial import build_financial_tools

from agents.tools.guard import FinancialToolGuard

from agents.prompts.financial_analyst import (
    build_financial_system_prompt,
)

from agents.financial_state import FinancialAgentState

from agents.financial_evidence import (
    collect_sources,
    compact_tool_result,
    render_evidence_report,
)

from agents.financial_schemas import (
    FinancialAgentResponse,
    FinancialAgentStatus,
    FinancialAgentTelemetry,
)

from agents.settings import (
    FINANCIAL_AGENT_MAX_MODEL_CALLS,
    FINANCIAL_AGENT_MAX_TOOL_CALLS,
    FINANCIAL_AGENT_MAX_CALLS_PER_TURN,
    FINANCIAL_AGENT_MAX_PROMPT_TOKENS,
)


class FinancialAnalystAgent:

    def __init__(
        self,
        registry=None,
        llm=None,
        token_counter=None,
    ):

        self.registry = (
            registry
            if registry is not None
            else FinancialToolRegistry()
        )

        self.llm = (
            llm
            if llm is not None
            else create_agent_llm()
        )

        self.token_counter = (
            token_counter
            if token_counter is not None
            else FinancialTokenCounter()
        )

        self.tools = build_financial_tools(
            self.registry
        )

        self.guard = FinancialToolGuard(
            self.registry
        )

        self.bound_model = self.llm.bind_tools(
            self.tools
        )

        self.graph = self.build_graph()

    def build_graph(self):

        builder = StateGraph(
            FinancialAgentState
        )

        builder.add_node(
            "financial_model",
            self.model_node,
        )

        builder.add_node(
            "execute_tools",
            self.tool_node,
        )

        builder.add_edge(
            START,
            "financial_model",
        )

        builder.add_conditional_edges(

            "financial_model",

            self.route_model,

            {
                "tools": "execute_tools",
                "end": END,
            },
        )

        builder.add_conditional_edges(

            "execute_tools",

            self.route_tools,

            {
                "model": "financial_model",
                "end": END,
            },
        )

        return builder.compile()

    def estimate_prompt_tokens(self, messages):

        payload = {

            "messages": [

                message.model_dump(mode="json")

                for message in messages
            ],

            "tools": self.registry.list_tools(),
        }

        serialized = json.dumps(
            payload,
            default=str,
        )

        return self.token_counter.count_tokens(
            serialized
        )

    def model_node(self, state):

        if (
            state["model_calls"]
            >= FINANCIAL_AGENT_MAX_MODEL_CALLS
        ):

            return {
                "pending_calls": [],
                "stop_reason": "model_budget_exhausted",
            }

        if (
            state["tool_attempts"]
            >= FINANCIAL_AGENT_MAX_TOOL_CALLS
        ):

            return {
                "pending_calls": [],
                "stop_reason": "tool_budget_exhausted",
            }

        messages = state["messages"]

        estimated = self.estimate_prompt_tokens(
            messages
        )

        if estimated > FINANCIAL_AGENT_MAX_PROMPT_TOKENS:

            return {

                "pending_calls": [],

                "stop_reason": "context_budget_exhausted",

                "warnings": state["warnings"] + [
                    f"Estimated prompt tokens: {estimated}"
                ],
            }

        started = time.perf_counter()

        try:

            response = self.bound_model.invoke(
                messages
            )

        except Exception as exc:

            return {

                "pending_calls": [],

                "model_calls": state["model_calls"] + 1,

                "inference_latency_ms": (
                    state["inference_latency_ms"]
                    + (time.perf_counter() - started) * 1000
                ),

                "stop_reason": "model_error",

                "warnings": state["warnings"] + [
                    f"Model invocation failed: {type(exc).__name__}"
                ],
            }

        elapsed = (
            time.perf_counter() - started
        ) * 1000

        calls = list(response.tool_calls)

        warnings = list(state["warnings"])

        if response.invalid_tool_calls:

            warnings.append(
                "Model produced invalid tool calls"
            )

        stop_reason = ""

        if response.invalid_tool_calls:

            stop_reason = "invalid_tool_calls"

        elif not calls:

            stop_reason = "model_finished"

        elif len(calls) > FINANCIAL_AGENT_MAX_CALLS_PER_TURN:

            stop_reason = "per_turn_tool_limit"

            warnings.append(
                "Model requested too many tools in one turn"
            )

        if stop_reason:

            calls = []

        return {

            "messages": messages + [response],

            "pending_calls": calls,

            "model_calls": state["model_calls"] + 1,

            "inference_latency_ms": (
                state["inference_latency_ms"] + elapsed
            ),

            "warnings": warnings,

            "stop_reason": stop_reason,
        }

    @staticmethod
    def route_model(state):

        if state["stop_reason"]:

            return "end"

        if state["pending_calls"]:

            return "tools"

        return "end"

    def tool_node(self, state):

        messages = list(state["messages"])

        executions = list(state["executions"])

        seen = set(state["seen_calls"])

        attempts = state["tool_attempts"]

        warnings = list(state["warnings"])

        calls = state["pending_calls"]

        remaining = (
            FINANCIAL_AGENT_MAX_TOOL_CALLS - attempts
        )

        if len(calls) > remaining:

            return {

                "pending_calls": [],

                "stop_reason": "tool_budget_exhausted",

                "warnings": warnings + [
                    "Requested tool batch exceeds remaining budget"
                ],
            }

        ids = [call.get("id") for call in calls]

        if (
            any(not item for item in ids)
            or len(ids) != len(set(ids))
        ):

            return {

                "pending_calls": [],

                "stop_reason": "invalid_tool_call_ids",

                "warnings": warnings + [
                    "Missing or duplicate tool call identifiers"
                ],
            }

        for call in calls:

            attempts += 1

            execution = self.guard.execute(

                call,

                state["request"],

                seen,
            )

            executions.append(execution)

            messages.append(

                ToolMessage(

                    content=compact_tool_result(
                        execution
                    ),

                    tool_call_id=execution.call_id,
                )
            )

        return {

            "messages": messages,

            "executions": executions,

            "seen_calls": sorted(seen),

            "tool_attempts": attempts,

            "pending_calls": [],

            "warnings": warnings,
        }

    @staticmethod
    def route_tools(state):

        if state["stop_reason"]:

            return "end"

        if (
            state["tool_attempts"]
            >= FINANCIAL_AGENT_MAX_TOOL_CALLS
        ):

            return "end"

        if (
            state["model_calls"]
            >= FINANCIAL_AGENT_MAX_MODEL_CALLS
        ):

            return "end"

        return "model"

    def research(self, request):

        started = time.perf_counter()

        request_id = uuid4().hex

        inferred = set(
            extract_tickers(request.question)
        )

        explicit = set(request.tickers)

        if explicit and inferred - explicit:

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=request.tickers,

                as_of=request.as_of.isoformat(),

                status=(
                    FinancialAgentStatus.CLARIFICATION_REQUIRED
                ),

                answer=(
                    "Company names in the question conflict "
                    "with the requested company scope."
                ),
            )

        tickers = sorted(explicit or inferred)

        if not tickers:

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=[],

                as_of=request.as_of.isoformat(),

                status=(
                    FinancialAgentStatus.CLARIFICATION_REQUIRED
                ),

                answer="Please specify a supported company.",
            )

        request = request.model_copy(
            update={"tickers": tickers}
        )

        state = {

            "request_id": request_id,

            "request": request,

            "messages": [

                SystemMessage(
                    content=build_financial_system_prompt(
                        request
                    )
                ),

                HumanMessage(
                    content=request.question
                ),
            ],

            "pending_calls": [],

            "executions": [],

            "seen_calls": [],

            "model_calls": 0,

            "tool_attempts": 0,

            "inference_latency_ms": 0.0,

            "warnings": [],

            "stop_reason": "",
        }

        try:

            result = self.graph.invoke(

                state,

                config={
                    "recursion_limit": 20
                },
            )

        except Exception as exc:

            return FinancialAgentResponse(

                request_id=request_id,

                question=request.question,

                tickers=tickers,

                as_of=request.as_of.isoformat(),

                status=FinancialAgentStatus.FAILED,

                answer="Financial agent execution failed.",

                warnings=[type(exc).__name__],
            )

        executions = result["executions"]

        successful = [
            item for item in executions
            if item.status == "success"
        ]

        partial = [
            item for item in executions
            if item.status == "partial"
        ]

        blocked = [
            item for item in executions
            if item.status == "blocked"
        ]

        warnings = list(result["warnings"])

        stop_reason = result["stop_reason"]

        if not stop_reason:

            stop_reason = "execution_budget_reached"

        if stop_reason != "model_finished":

            warnings.append(
                f"Agent stopped: {stop_reason}"
            )

        if successful or partial:

            # Evidence retrieval does not yet prove
            # complete coverage of the user's question.
            status = FinancialAgentStatus.PARTIAL

        elif blocked:

            status = FinancialAgentStatus.BLOCKED

        elif (
            stop_reason == "model_error"
            or any(
                item.status == "error"
                for item in executions
            )
        ):

            status = FinancialAgentStatus.FAILED

        else:

            status = FinancialAgentStatus.UNAVAILABLE

        sources = collect_sources([

            item.data

            for item in executions

            if item.status in {"success", "partial"}
        ])

        telemetry = FinancialAgentTelemetry(

            model_calls=result["model_calls"],

            tool_attempts=result["tool_attempts"],

            executed_tools=sum(
                item.executed for item in executions
            ),

            successful_tools=len(successful),

            partial_tools=len(partial),

            blocked_tools=len(blocked),

            error_tools=sum(
                item.status == "error"
                for item in executions
            ),

            duplicate_calls=sum(
                item.status == "duplicate"
                for item in executions
            ),

            inference_latency_ms=(
                result["inference_latency_ms"]
            ),

            tool_latency_ms=sum(
                item.latency_ms
                for item in executions
            ),

            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )

        return FinancialAgentResponse(

            request_id=request_id,

            question=request.question,

            tickers=tickers,

            as_of=request.as_of.isoformat(),

            status=status,

            answer=render_evidence_report(executions),

            executions=executions,

            sources=sources,

            warnings=warnings,

            telemetry=telemetry,
        )
