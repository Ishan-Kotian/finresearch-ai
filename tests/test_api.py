import threading
import time
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from synthetic_research_data import AS_OF, SyntheticCoverage, build_team

from agents.graphs.supervisor import ResearchSupervisor
from agents.supervisor_planner import SupervisorPlanner
from api.app import create_app
from api.jobs import JobRunner


@pytest.fixture(scope="module")
def supervisor(tmp_path_factory):
    return ResearchSupervisor(
        planner=SupervisorPlanner(coverage=SyntheticCoverage()),
        team=build_team(
            tmp_path_factory.mktemp("d"), {"SEC 8-K": lambda: []}
        ),
    )


class SlowSupervisor:
    """Runs until told to finish one step at a time."""

    def __init__(self):
        self.started = threading.Event()
        self.step = threading.Event()

    def research(self, request, on_event):
        self.started.set()
        on_event("plan: 2 tasks")
        self.step.wait(5)
        on_event("T01 done")
        raise AssertionError("ran past a cancelled step")


def make_client(supervisor, **options):
    settings = {
        key: options.pop(key)
        for key in ("max_waiting", "max_kept") if key in options
    }
    runner = JobRunner(lambda: supervisor, **settings)
    return TestClient(create_app(runner, required_data=(), **options))


@pytest.fixture
def client(supervisor):
    with make_client(supervisor) as client:
        yield client


@pytest.fixture
def slow():
    supervisor = SlowSupervisor()
    yield supervisor
    supervisor.step.set()


def ask(client, question="AMD revenue in FY2025", **fields):
    return client.post(
        "/research", json={"question": question, "as_of": str(AS_OF), **fields}
    )


def wait_for(client, job_id, *statuses):
    for _ in range(200):
        job = client.get(f"/research/{job_id}").json()
        if job["status"] in statuses:
            return job
        time.sleep(0.05)
    raise AssertionError(job)


def test_question_to_report(client):
    created = ask(client)
    assert created.status_code == 202
    location = created.headers["location"]
    job = wait_for(client, created.json()["id"], "done")
    assert job["result"]["status"] == "complete"
    assert job["result"]["findings"][0]["evidence_ids"]
    assert job["progress"][0].startswith("plan")
    assert job["finished_at"]

    page = client.get(f"{location}/report.html")
    assert "<h1>AMD revenue in FY2025</h1>" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]
    markdown = client.get(f"{location}/report.md")
    assert markdown.text.startswith("# AMD revenue")


def test_unclear_question_is_a_result_not_an_error(client):
    job = wait_for(
        client, ask(client, "Should I buy AMD?").json()["id"], "done"
    )
    assert job["result"]["status"] == "clarification_required"
    assert "advice" in job["result"]["message"]


@pytest.mark.parametrize(
    "fields",
    [
        {"question": "x"},
        {"question": "a" * 2001},
        {"tickers": ["TSLA"]},
        {"mode": "turbo"},
        {"as_of": str(date.today() + timedelta(days=1))},
        {"unknown": 1},
    ],
)
def test_bad_input_is_rejected(client, fields):
    assert ask(client, **{"question": "AMD revenue", **fields}).status_code == (
        422
    )


def test_cutoff_defaults_to_today(client):
    created = client.post("/research", json={"question": "Should I buy AMD?"})
    job = wait_for(client, created.json()["id"], "done")
    assert job["result"]["request"]["as_of"] == str(date.today())


def test_plain_address_opens_the_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.headers["location"] == "/docs"


def test_unknown_job(client):
    assert client.get("/research/nope").status_code == 404
    assert client.get("/research/nope/report.html").status_code == 404
    assert client.delete("/research/nope").status_code == 404


def test_running_job_can_be_cancelled(slow):
    with make_client(slow) as client:
        job_id = ask(client).json()["id"]
        assert slow.started.wait(5)
        assert client.get(f"/research/{job_id}/report.md").status_code == 409
        client.delete(f"/research/{job_id}")
        slow.step.set()
        job = wait_for(client, job_id, "cancelled", "failed")
        assert job["status"] == "cancelled"
        assert job["result"] is None


def test_queue_is_bounded_and_queued_jobs_cancel_at_once(slow):
    with make_client(slow, max_waiting=1) as client:
        ask(client)
        assert slow.started.wait(5)
        queued = ask(client).json()["id"]
        refused = ask(client)
        assert refused.status_code == 429
        assert refused.headers["retry-after"]
        cancelled = client.delete(f"/research/{queued}").json()
        assert cancelled["status"] == "cancelled"
        assert ask(client).status_code == 202


class BrokenSupervisor:
    def research(self, *_, **__):
        raise RuntimeError("secret detail")


def test_failure_hides_internal_details():
    with make_client(BrokenSupervisor()) as client:
        job = wait_for(client, ask(client).json()["id"], "failed")
        assert "secret" not in str(job)
        assert job["error"]


def test_old_jobs_are_forgotten():
    with make_client(BrokenSupervisor(), max_kept=2) as client:
        ids = []
        for _ in range(3):
            ids.append(ask(client).json()["id"])
            wait_for(client, ids[-1], "failed")
        assert client.get(f"/research/{ids[0]}").status_code == 404
        assert client.get(f"/research/{ids[2]}").status_code == 200


def test_api_key(supervisor):
    with make_client(supervisor, api_key="k3y") as client:
        assert ask(client).status_code == 401
        assert client.get("/research/x").status_code == 401
        assert client.get("/health").status_code == 200
        client.headers["X-API-Key"] = "k3y"
        assert ask(client).status_code == 202


def test_ready_names_missing_data(supervisor, tmp_path):
    app = create_app(
        JobRunner(lambda: supervisor),
        required_data=(tmp_path / "facts.parquet",),
    )
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["missing"] == ["facts.parquet"]


def test_progress_arrives_while_specialists_run(supervisor):
    """The first specialist is reported before the last one finishes."""
    import threading

    reported = threading.Event()
    in_time = []
    team = supervisor.team
    original = team.run

    def run(task, request):
        if task.task_id == "T03":
            # Waits for the T01 line, which only streaming can deliver here.
            in_time.append(reported.wait(timeout=20))
        return original(task, request)

    def on_event(line):
        if line.split()[0] == "T01":
            reported.set()

    team.run = run
    try:
        supervisor.research(
            create_request("How is AMD doing?"), on_event=on_event
        )
    finally:
        del team.run
    assert in_time == [True]


def create_request(question):
    from agents.supervisor_schemas import SupervisorRequest

    return SupervisorRequest(question=question, as_of=AS_OF)
