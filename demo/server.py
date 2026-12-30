"""Public demo: the supervisor limited to SEC financial figures.

Share prices are left out because Yahoo's data may not be republished, and
filing text because it needs the local language model. The page and the API
are one app, so a single Vercel project can serve both.
"""

import logging
from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from agents.data_coverage import LocalDataCoverage
from agents.graphs.supervisor import ResearchSupervisor
from agents.schemas import AgentName
from agents.supervisor_planner import (
    ADVICE,
    PlanningError,
    SupervisorPlanner,
    has,
)
from agents.supervisor_schemas import SupervisorRequest, TaskStatus
from demo.view import build_history, build_view


logger = logging.getLogger(__name__)

PAGE = Path(__file__).with_name("index.html")
MAX_QUESTION = 300
# From this date, comparing any of the five companies has a prior year to
# work out growth from. Checked on the real data.
EARLIEST = date(2022, 8, 1)
NOT_HERE = {
    AgentName.MARKET: "share prices",
    AgentName.RISK: "risk",
    AgentName.NEWS: "news",
    AgentName.SEC_RESEARCH: "filing text",
}


class DemoPlanner(SupervisorPlanner):
    """Keeps the financial specialist and says what was left out."""

    def plan(self, request):
        self.left_out = []
        try:
            plan = super().plan(request)
        except PlanningError as error:
            if has(ADVICE, request.question):
                # The usual reply suggests topics this demo leaves out.
                raise PlanningError(
                    "I can't forecast or give buy or sell advice. Try asking "
                    "about revenue, margins, profit, cash flow or debt."
                ) from error
            raise
        if self.left_out:
            plan.warnings.append(
                "This demo covers SEC financial figures only. It did not "
                f"look at {', '.join(self.left_out)}."
            )
        return plan

    def select_agents(self, question, tickers):
        selected = super().select_agents(question, tickers)
        self.left_out = [NOT_HERE[a] for a in selected if a in NOT_HERE]
        if AgentName.FINANCIAL not in selected:
            raise PlanningError(
                "This demo covers SEC financial figures only. Try asking "
                "about revenue, margins, profit, cash flow or debt."
            )
        return [AgentName.FINANCIAL]


@lru_cache(maxsize=1)
def shared_coverage():
    return LocalDataCoverage()


@lru_cache(maxsize=1)
def shared_team():
    from agents.supervisor_adapters import SpecialistTeam

    return SpecialistTeam()


@lru_cache(maxsize=256)
def answer(question, as_of):
    # A planner holds state for one question, so each question gets its own.
    supervisor = ResearchSupervisor(
        planner=DemoPlanner(coverage=shared_coverage()), team=shared_team()
    )
    response = supervisor.research(
        SupervisorRequest(question=question, as_of=as_of)
    )
    broken = {TaskStatus.FAILED, TaskStatus.UNAVAILABLE}
    # A specialist that ran reports its own status. "Unavailable" then only
    # means a figure was not public yet, such as growth for the first year.
    if any(
        item.status in broken and not item.agent_status
        for item in response.outcomes
    ):
        # Raising keeps a fault on our side out of the caches.
        raise RuntimeError("The financial specialist could not run")
    if not response.findings:
        return {
            "status": response.status.value,
            "message": response.message,
            "result": None,
        }
    store = shared_team().get(AgentName.FINANCIAL).registry.handlers.store
    result = build_view(response)
    result["history"] = {
        ticker: build_history(store, ticker, as_of)
        for ticker in response.request.tickers
    }
    return {
        "status": response.status.value,
        "message": None,
        "result": result,
    }


def create_app():
    app = FastAPI(title="FinResearch AI demo", version="1.0.0")
    # Public, read-only data and no cookies, so any site may read it. The
    # Hugging Face page needs this.
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["GET"]
    )

    @app.get("/", include_in_schema=False)
    def home():
        return HTMLResponse(PAGE.read_text(encoding="utf-8"))

    # Plain functions run in a worker thread, so one question does not
    # hold up the others.
    @app.get("/api/research")
    def research(
        response: Response,
        question: str = Query(min_length=3, max_length=MAX_QUESTION),
        as_of: date | None = None,
    ):
        """Answer one question, using only filings public by `as_of`."""
        today = date.today()
        if as_of and not EARLIEST <= as_of <= today:
            raise HTTPException(
                422,
                f"Pick a date from {EARLIEST:%B} {EARLIEST.day}, "
                f"{EARLIEST.year} to today.",
            )
        try:
            result = answer(" ".join(question.split()), as_of or today)
        except Exception as error:
            logger.exception("Demo question failed")
            raise HTTPException(
                500, "The research could not be completed."
            ) from error
        # Repeat questions are served by the CDN without running Python.
        response.headers["Cache-Control"] = "public, max-age=0, s-maxage=3600"
        return result

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    return app


app = create_app()
