"""LangGraph supervisor: plan, run specialists, check, report."""

import logging
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents.supervisor_adapters import SpecialistTeam
from agents.supervisor_charts import build_charts
from agents.supervisor_critic import review
from agents.supervisor_narrative import write_narrative
from agents.supervisor_planner import PlanningError, SupervisorPlanner
from agents.supervisor_report import render_report
from agents.supervisor_schemas import (
    Evidence,
    Finding,
    NarrativeSentence,
    RejectedFinding,
    SupervisorPlan,
    SupervisorRequest,
    SupervisorResponse,
    SupervisorStatus,
    SupervisorTask,
    TaskOutcome,
    TaskStatus,
)
from agents.supervisor_settings import (
    SUPERVISOR_LIMITATIONS,
    SUPERVISOR_MAX_CONCURRENCY,
    SUPERVISOR_TIME_BUDGET_SECONDS,
)


logger = logging.getLogger(__name__)


class SupervisorState(TypedDict, total=False):
    request: SupervisorRequest
    deadline: float
    plan: SupervisorPlan
    # Set when the question can't be researched as asked.
    stopped: SupervisorStatus
    message: str
    # Filled in by the parallel specialist branches.
    outcomes: Annotated[list[TaskOutcome], operator.add]
    findings: list[Finding]
    evidence: list[Evidence]
    rejected: list[RejectedFinding]
    narrative: list[NarrativeSentence]
    narrative_note: str
    trace: Annotated[list[str], operator.add]


class SpecialistInput(TypedDict):
    task: SupervisorTask
    request: SupervisorRequest
    deadline: float


class ResearchSupervisor:
    def __init__(
        self,
        planner=None,
        team=None,
        client_factory=None,
        time_budget=SUPERVISOR_TIME_BUDGET_SECONDS,
        max_concurrency=SUPERVISOR_MAX_CONCURRENCY,
    ):
        self.planner = planner or SupervisorPlanner()
        self.team = team or SpecialistTeam()
        self.client_factory = client_factory
        self.time_budget = time_budget
        self.max_concurrency = max_concurrency
        self.graph = self.build_graph()

    # Nodes

    def plan(self, state):
        try:
            plan = self.planner.plan(state["request"])
        except PermissionError as error:
            return {
                "stopped": SupervisorStatus.BLOCKED,
                "message": str(error),
                "trace": ["plan: blocked"],
            }
        except PlanningError as error:
            return {
                "stopped": SupervisorStatus.CLARIFICATION_REQUIRED,
                "message": str(error),
                "trace": ["plan: needs clarification"],
            }
        # The planner may have found the companies in the question.
        tickers = list(
            dict.fromkeys(
                ticker for task in plan.tasks for ticker in task.tickers
            )
        )
        return {
            "plan": plan,
            "request": state["request"].model_copy(
                update={"tickers": tickers}
            ),
            "trace": [f"plan: {len(plan.tasks)} tasks"],
        }

    @staticmethod
    def dispatch(state):
        if state.get("stopped"):
            return END
        return [
            Send(
                "specialist",
                SpecialistInput(
                    task=task,
                    request=state["request"],
                    deadline=state["deadline"],
                ),
            )
            for task in state["plan"].tasks
        ]

    def specialist(self, state):
        task = state["task"]
        if time.monotonic() >= state["deadline"]:
            outcome = TaskOutcome(
                task=task,
                status=TaskStatus.SKIPPED,
                warnings=["The time budget ran out"],
            )
        else:
            outcome = self.team.run(task, state["request"])
        return {
            "outcomes": [outcome],
            "trace": [
                f"{task.task_id} {task.agent.value}: "
                f"{outcome.status.value}, {len(outcome.findings)} findings, "
                f"{outcome.latency_ms:.0f} ms"
            ],
        }

    @staticmethod
    def critic(state):
        request = state["request"]
        # Branches can finish in any order. Keep the plan's order.
        outcomes = sorted(
            state["outcomes"], key=lambda item: item.task.task_id
        )
        findings, evidence, rejected = review(
            outcomes, set(request.tickers), request.as_of
        )
        return {
            "findings": findings,
            "evidence": evidence,
            "rejected": rejected,
            "trace": [
                f"critic: {len(findings)} accepted, {len(rejected)} left out"
            ],
        }

    @staticmethod
    def route_after_critic(state):
        if state["request"].summarize and state["findings"]:
            return "summarize"
        return END

    def summarize(self, state):
        if self.client_factory is not None:
            client = self.client_factory()
        else:
            from llm.ollama_client import OllamaClient

            client = OllamaClient()
        try:
            sentences, note = write_narrative(
                state["request"].question, state["findings"], client
            )
        finally:
            client.close()
        return {
            "narrative": sentences,
            "narrative_note": note,
            "trace": [
                "summary: "
                + (f"{len(sentences)} sentences" if sentences else "none")
            ],
        }

    def build_graph(self):
        builder = StateGraph(SupervisorState)
        builder.add_node("plan", self.plan)
        builder.add_node("specialist", self.specialist)
        builder.add_node("critic", self.critic)
        builder.add_node("summarize", self.summarize)
        builder.add_edge(START, "plan")
        builder.add_conditional_edges(
            "plan", self.dispatch, ["specialist", END]
        )
        builder.add_edge("specialist", "critic")
        builder.add_conditional_edges(
            "critic", self.route_after_critic, ["summarize", END]
        )
        builder.add_edge("summarize", END)
        return builder.compile()

    # Entry point

    @staticmethod
    def overall_status(outcomes, findings):
        if not findings:
            return SupervisorStatus.UNAVAILABLE
        if all(item.status == TaskStatus.ANSWERED for item in outcomes):
            return SupervisorStatus.COMPLETE
        return SupervisorStatus.PARTIAL

    def charts(self, state):
        request = state["request"]
        try:
            return build_charts(
                state["findings"],
                state["evidence"],
                request.tickers,
                state["plan"],
                self.planner.coverage,
                request.as_of,
            )
        except Exception:
            # A chart problem must not cost the reader the report.
            logger.exception("Charts could not be built")
            return []

    def research(self, request, on_event=None) -> SupervisorResponse:
        """Run one question.

        `on_event` receives each trace line as its step finishes. If it
        raises, the run stops there and the error reaches the caller.
        """
        started = time.monotonic()
        state = {
            "request": request,
            "deadline": started + self.time_budget,
            "outcomes": [],
            "trace": [],
        }
        for mode, chunk in self.graph.stream(
            state,
            config={"max_concurrency": self.max_concurrency},
            # Updates arrive as each specialist finishes. Values arrive
            # only after all of them have.
            stream_mode=["updates", "values"],
        ):
            if mode == "values":
                state = chunk
            elif on_event is not None:
                for update in chunk.values():
                    for line in update.get("trace", []):
                        on_event(line)

        outcomes = sorted(
            state.get("outcomes", []), key=lambda item: item.task.task_id
        )
        findings = state.get("findings", [])
        stopped = state.get("stopped")
        message = state.get("message", "")
        if not stopped and not findings:
            message = "No specialist returned evidence for this question."

        response = SupervisorResponse(
            request=state["request"],
            status=stopped or self.overall_status(outcomes, findings),
            message=message,
            plan=state.get("plan") or SupervisorPlan(),
            outcomes=outcomes,
            findings=findings,
            evidence=state.get("evidence", []),
            charts=self.charts(state) if findings else [],
            rejected=state.get("rejected", []),
            narrative=state.get("narrative", []),
            narrative_note=state.get("narrative_note", ""),
            limitations=list(SUPERVISOR_LIMITATIONS),
            trace=state.get("trace", []),
            total_latency_ms=(time.monotonic() - started) * 1000,
        )
        response.report = render_report(response)
        return response
