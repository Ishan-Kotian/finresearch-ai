import logging
import time

from uuid import uuid4

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from agents.competitor_state import (
    CompetitorAgentState,
)

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorAgentResponse,
    CompetitorAgentStatus,
    CompetitorAgentTelemetry,
)

from agents.competitor_settings import (
    MAX_ENGINE_CALLS,
    MAX_GRAPH_STEPS,
)

from agents.tools.competitor_guard import (
    validate_agent_request,
    validate_competitor_output,
)

from agents.competitor_evidence import (
    render_competitor_report,
)


logger = logging.getLogger(__name__)


class CompetitorAnalystAgent:

    def __init__(self, engine=None):

        self.engine = engine

        self.graph = self.build_graph()

    def get_engine(self):

        if self.engine is None:

            from competitor.unified_engine import (
                UnifiedCompetitorEngine,
            )

            self.engine = UnifiedCompetitorEngine()

        return self.engine

    def trace(self, state, node):

        return [
            *state.get("executed_nodes", []),
            node,
        ]

    def validate_request(self, state):

        update = {
            "executed_nodes": self.trace(
                state,
                "validate_request",
            )
        }

        try:

            validate_agent_request(
                state["request"]
            )

        except ValueError as error:

            update.update({
                "status": CompetitorAgentStatus.BLOCKED,
                "warnings": [
                    *state.get("warnings", []),
                    str(error),
                ],
            })

        return update

    def build_plan(self, state):

        request = state["request"].research

        return {
            "selected_domains": [
                domain.value
                for domain in request.requested_domains
            ],

            "executed_nodes": self.trace(
                state,
                "build_plan",
            ),
        }

    def execute_engine(self, state):

        started = time.perf_counter()

        update = {

            "executed_nodes": self.trace(
                state,
                "execute_engine",
            ),
        }

        calls = state.get("engine_calls", 0)

        if calls >= MAX_ENGINE_CALLS:

            update.update({

                "status": CompetitorAgentStatus.BLOCKED,

                "warnings": [
                    *state.get("warnings", []),
                    "Engine call budget exceeded",
                ],
            })

            return update

        update["engine_calls"] = calls + 1

        try:

            engine = self.get_engine()

            update["raw_result"] = engine.analyze(
                state["request"].research
            )

        except FileNotFoundError:

            update.update({

                "status": CompetitorAgentStatus.UNAVAILABLE,

                "warnings": [
                    *state.get("warnings", []),
                    "Required research dataset unavailable",
                ],
            })

        except Exception as error:

            logger.exception(
                "Competitor engine execution failed"
            )

            update.update({

                "status": CompetitorAgentStatus.FAILED,

                "warnings": [
                    *state.get("warnings", []),
                    "Engine execution failed: "
                    + type(error).__name__,
                ],
            })

        update["engine_latency_ms"] = (
            time.perf_counter() - started
        ) * 1000

        return update

    def validate_output(self, state):

        update = {

            "executed_nodes": self.trace(
                state,
                "validate_output",
            ),
        }

        try:

            result, payload_bytes = (
                validate_competitor_output(
                    state["raw_result"],
                    state["request"],
                )
            )

            status = CompetitorAgentStatus(
                result.status.value
            )

            update.update({

                "status": status,

                "validation_performed": True,

                "payload_bytes": payload_bytes,

                "warnings": [
                    *state.get("warnings", []),
                    *result.warnings,
                ],
            })

            if status in {

                CompetitorAgentStatus.SUCCESS,

                CompetitorAgentStatus.PARTIAL,
            }:

                update["validated_result"] = result

        except Exception as error:

            logger.exception(
                "Competitor publication blocked"
            )

            update.update({

                "status": CompetitorAgentStatus.BLOCKED,

                "validated_result": None,

                "warnings": [
                    *state.get("warnings", []),
                    "Publication validation failed: "
                    + type(error).__name__,
                ],
            })

        return update

    def finalize(self, state):

        status = state.get(
            "status",
            CompetitorAgentStatus.FAILED,
        )

        result = state.get("validated_result")

        accepted = status in {

            CompetitorAgentStatus.SUCCESS,

            CompetitorAgentStatus.PARTIAL,
        }

        if accepted and result is not None:

            answer = render_competitor_report(result)

        else:

            result = None

            answer = (
                "Competitor research could not be published. "
                f"Status: {status.value}."
            )

        response = CompetitorAgentResponse(

            request_id=state["request_id"],

            request=state["request"],

            status=status,

            answer=answer,

            selected_domains=state.get(
                "selected_domains",
                [],
            ),

            data=result,

            warnings=state.get("warnings", []),

            telemetry=CompetitorAgentTelemetry(

                engine_calls=state.get(
                    "engine_calls",
                    0,
                ),

                routing_llm_calls=0,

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

                executed_nodes=self.trace(
                    state,
                    "finalize",
                ),
            ),
        )

        return {"response": response}

    def route_after_validation(self, state):

        if state.get("status") is not None:
            return "finalize"

        return "build_plan"

    def route_after_execution(self, state):

        if state.get("status") is not None:
            return "finalize"

        return "validate_output"

    def build_graph(self):

        graph = StateGraph(
            CompetitorAgentState
        )

        graph.add_node(
            "validate_request",
            self.validate_request,
        )

        graph.add_node(
            "build_plan",
            self.build_plan,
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

            self.route_after_validation,

            {
                "build_plan": "build_plan",
                "finalize": "finalize",
            },
        )

        graph.add_edge(
            "build_plan",
            "execute_engine",
        )

        graph.add_conditional_edges(

            "execute_engine",

            self.route_after_execution,

            {
                "validate_output": "validate_output",
                "finalize": "finalize",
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

        started = time.perf_counter()

        request_id = str(uuid4())

        request = CompetitorAgentRequest.model_validate(
            request.model_dump(mode="python")
            if hasattr(request, "model_dump")
            else request
        )

        initial_state = {

            "request_id": request_id,

            "request": request,

            "started_at": started,

            "engine_calls": 0,

            "engine_latency_ms": 0,

            "payload_bytes": 0,

            "validation_performed": False,

            "executed_nodes": [],

            "warnings": [],
        }

        try:

            final_state = self.graph.invoke(

                initial_state,

                config={
                    "recursion_limit": MAX_GRAPH_STEPS
                },
            )

            return final_state["response"]

        except Exception as error:

            logger.exception(
                "Competitor agent failed"
            )

            return CompetitorAgentResponse(

                request_id=request_id,

                request=request,

                status=CompetitorAgentStatus.FAILED,

                answer="Competitor agent execution failed.",

                warnings=[
                    type(error).__name__
                ],

                telemetry=CompetitorAgentTelemetry(

                    total_latency_ms=(
                        time.perf_counter() - started
                    ) * 1000,
                ),
            )
