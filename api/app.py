"""HTTP API for research questions.

    python -m uvicorn api.app:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000/docs. Set FINRESEARCH_API_KEY to require an
X-API-Key header on every research request.
"""

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import (
    HTMLResponse,
    PlainTextResponse,
    RedirectResponse,
)

from api.jobs import JobRunner, JobStatus, QueueFull
from api.schemas import Health, JobView, ResearchInput


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_DATA = (
    ROOT / "data/financial/validated_facts.parquet",
    ROOT / "data/financial/fiscal_calendar.json",
    ROOT / "data/market_intelligence/validated_market_prices.parquet",
)

# Reports hold text from filings and feeds. They need no scripts and no
# outside content, so the browser is told to allow neither.
REPORT_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'"
    ),
    "X-Content-Type-Options": "nosniff",
}


def make_supervisor():
    from agents.graphs.supervisor import ResearchSupervisor

    return ResearchSupervisor()


def view(job):
    result = None
    if job.status == JobStatus.DONE:
        result = job.response.model_dump(mode="json", exclude={"report"})
    return JobView(
        id=job.id,
        status=job.status,
        question=job.request.question,
        created_at=job.created_at,
        finished_at=job.finished_at,
        progress=list(job.progress),
        error=(
            "The research could not be completed. See the server log."
            if job.status == JobStatus.FAILED
            else None
        ),
        result=result,
    )


def create_app(runner=None, api_key=None, required_data=REQUIRED_DATA):
    runner = runner or JobRunner(make_supervisor)

    @asynccontextmanager
    async def lifespan(_):
        yield
        runner.close()

    app = FastAPI(
        title="FinResearch AI",
        description=(
            "Cited research on AAPL, AMD, GOOGL, MSFT and NVDA from local "
            "data. Not investment advice."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def check_key(x_api_key: str = Header(default="")):
        if api_key and not secrets.compare_digest(
            x_api_key.encode(), api_key.encode()
        ):
            raise HTTPException(401, "Missing or wrong X-API-Key header")

    def find_job(job_id: str):
        job = runner.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job")
        return job

    def finished_job(job=Depends(find_job)):
        if job.status != JobStatus.DONE:
            raise HTTPException(
                409, f"No report: this job is {job.status.value}"
            )
        return job

    secured = [Depends(check_key)]

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health() -> Health:
        """The server is up."""
        return Health(status="ok")

    @app.get("/ready")
    def ready(response: Response) -> Health:
        """The local datasets exist, so questions can be answered."""
        missing = [path.name for path in required_data if not path.exists()]
        if missing:
            response.status_code = 503
            return Health(status="not ready", missing=missing)
        return Health(status="ok")

    @app.post("/research", status_code=202, dependencies=secured)
    def start(body: ResearchInput, response: Response) -> JobView:
        """Queue a question. Poll the returned job until it is done."""
        try:
            job = runner.submit(body)
        except QueueFull as error:
            raise HTTPException(
                429,
                "Too many questions are waiting. Try again later.",
                headers={"Retry-After": "30"},
            ) from error
        response.headers["Location"] = f"/research/{job.id}"
        return view(job)

    @app.get("/research/{job_id}", dependencies=secured)
    def read(job=Depends(find_job)) -> JobView:
        """Status and progress, plus the result once done."""
        return view(job)

    @app.delete("/research/{job_id}", dependencies=secured)
    def cancel(job=Depends(find_job)) -> JobView:
        """Cancel. A running job stops when its current step ends."""
        runner.cancel(job)
        return view(job)

    @app.get(
        "/research/{job_id}/report.html",
        dependencies=secured,
        response_class=HTMLResponse,
    )
    def html_report(job=Depends(finished_job)):
        from agents.supervisor_html import render_html

        return HTMLResponse(render_html(job.response), headers=REPORT_HEADERS)

    @app.get(
        "/research/{job_id}/report.md",
        dependencies=secured,
        response_class=PlainTextResponse,
    )
    def markdown_report(job=Depends(finished_job)):
        return PlainTextResponse(
            job.response.report, media_type="text/markdown"
        )

    return app


app = create_app(api_key=os.getenv("FINRESEARCH_API_KEY"))
