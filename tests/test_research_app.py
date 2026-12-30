from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from synthetic_research_data import SyntheticCoverage, build_team

from agents.graphs import supervisor as module
from agents.supervisor_planner import SupervisorPlanner


APP = str(Path(__file__).resolve().parents[1] / "apps" / "research_page.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    real = module.ResearchSupervisor
    ready = real(
        planner=SupervisorPlanner(coverage=SyntheticCoverage()),
        team=build_team(tmp_path, {"SEC 8-K": lambda: []}),
    )
    monkeypatch.setattr(module, "ResearchSupervisor", lambda: ready)
    return AppTest.from_file(APP, default_timeout=60).run()


def submit(app, question):
    app.text_input[0].set_value(question)
    return app.button[0].click().run()


def test_question_produces_a_report(app):
    submit(app, "Compare AMD and NVDA FY2025 gross margin")
    assert not app.exception
    assert any("gross margin" in item.value for item in app.markdown)


def test_unclear_question_shows_a_message(app):
    submit(app, "Should I buy AMD?")
    assert not app.exception
    assert "advice" in app.warning[0].value


def test_empty_question_is_rejected(app):
    submit(app, "")
    assert not app.exception
    assert app.error


def test_pages_do_not_hide_project_packages():
    # Streamlit puts apps/ first on the import path, so a page named
    # research.py is imported in place of the research package.
    root = Path(APP).parents[1]
    packages = {path.parent.name for path in root.glob("*/__init__.py")}
    pages = {path.stem for path in (root / "apps").glob("*.py")}
    assert "research" in packages
    assert not packages & pages
