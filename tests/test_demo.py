"""The public demo: SEC figures only, built into folders to upload."""

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient
from synthetic_research_data import SyntheticCoverage, build_facts, build_team

from demo import build, server


@pytest.fixture
def client(tmp_path, monkeypatch):
    team = build_team(tmp_path)
    monkeypatch.setattr(server, "shared_team", lambda: team)
    monkeypatch.setattr(server, "shared_coverage", SyntheticCoverage)
    server.answer.cache_clear()
    yield TestClient(server.create_app())
    server.answer.cache_clear()


def ask(client, question, **params):
    return client.get("/api/research", params={"question": question, **params})


def test_figures_come_with_filing_links_and_can_be_cached(client):
    reply = ask(client, "What was AMD's gross margin in FY2025?")
    assert reply.status_code == 200
    assert "60.0%" in reply.json()["report"]
    assert "https://www.sec.gov/" in reply.json()["report"]
    assert "s-maxage" in reply.headers["cache-control"]


def test_says_what_it_did_not_cover(client):
    report = ask(client, "How are AMD and NVDA doing?").json()["report"]
    assert "It did not look at share prices, risk, news." in report


@pytest.mark.parametrize(
    "question",
    [
        "What are NVDA share returns?",
        "Should I buy NVIDIA stock?",
        "What does AMD disclose about suppliers?",
    ],
)
def test_other_questions_get_a_message_and_no_report(client, question):
    body = ask(client, question).json()
    assert body["report"] is None
    assert body["message"]


def test_bad_input_is_refused(client):
    assert ask(client, "x" * 301).status_code == 422
    assert ask(client, "AMD revenue", as_of="2999-01-01").status_code == 422


def test_a_fault_is_not_cached(client, monkeypatch):
    team = server.shared_team()
    monkeypatch.setattr(team, "get", lambda name: 1 / 0)
    reply = ask(client, "What was AMD's revenue in FY2025?")
    assert reply.status_code == 500
    assert "cache-control" not in reply.headers
    monkeypatch.undo()
    assert server.answer.cache_info().currsize == 0


@pytest.fixture
def data_root(tmp_path):
    facts = tmp_path / build.FACTS
    facts.parent.mkdir(parents=True)
    build_facts().to_parquet(facts)
    (tmp_path / build.CALENDAR).write_text("{}")
    return tmp_path


def test_vercel_folder_runs_without_the_model_libraries(data_root, tmp_path):
    folder = build.build_vercel(tmp_path / "out", root=data_root)
    script = """
import sys
for name in ("torch", "transformers", "sentence_transformers", "faiss",
             "yfinance", "streamlit", "mcp"):
    sys.modules[name] = None
sys.path.insert(0, ".")
from app import app
from fastapi.testclient import TestClient
reply = TestClient(app).get(
    "/api/research", params={"question": "What was AMD's revenue in FY2025?"}
)
assert "$1.00 billion" in reply.json()["report"], reply.text
"""
    run = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=folder, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads((folder / "vercel.json").read_text())["functions"]


def test_vercel_folder_holds_no_other_data(data_root, tmp_path):
    folder = build.build_vercel(tmp_path / "out", root=data_root)
    data = {
        path.relative_to(folder)
        for path in folder.rglob("*")
        if path.is_file() and path.suffix not in {".py"}
    }
    assert {str(path) for path in data} == {
        "demo/index.html", "requirements.txt", ".python-version",
        "vercel.json", str(build.FACTS), str(build.CALENDAR),
    }


def test_rebuilding_keeps_the_vercel_project_link(data_root, tmp_path):
    folder = build.build_vercel(tmp_path / "out", root=data_root)
    (folder / ".vercel").mkdir()
    (folder / "old.txt").write_text("old")
    build.build_vercel(tmp_path / "out", root=data_root)
    assert (folder / ".vercel").exists()
    assert not (folder / "old.txt").exists()


def test_space_page_calls_the_given_address(tmp_path):
    folder = build.build_space(tmp_path, "https://demo.vercel.app/")
    assert 'const API = "https://demo.vercel.app";' in (
        folder / "index.html"
    ).read_text()
    assert "sdk: static" in (folder / "README.md").read_text()
    with pytest.raises(SystemExit):
        build.build_space(tmp_path, 'https://a.app";alert(1)//')


def test_settings_load_on_a_read_only_disk(monkeypatch):
    from pathlib import Path

    from config.settings import make_directory

    def refuse(*args, **kwargs):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(Path, "mkdir", refuse)
    make_directory(Path("data/bronze"))
