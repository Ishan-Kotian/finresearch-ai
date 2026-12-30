from datetime import date
from decimal import Decimal

import pytest
from synthetic_research_data import build_team

from agents.graphs.supervisor import ResearchSupervisor
from agents.schemas import AgentName
from agents.supervisor_planner import SupervisorPlanner
from agents.supervisor_schemas import SupervisorRequest
from evaluation.report_eval import __main__ as cli
from evaluation.report_eval import questions
from evaluation.report_eval.scoring import (
    ANSWER_COLUMNS,
    blank_answer_rows,
    interval,
    matches,
    parse_answer,
    read_csv,
    score_claims,
    write_csv,
)


class AllYears:
    """Every company filed fiscal years 2023 to 2026."""

    def fiscal_year_ends(self, tickers, as_of):
        return {
            ticker: {
                year: date(year, 6, 30)
                for year in range(2023, 2027)
                if date(year, 9, 30) <= as_of
            }
            for ticker in tickers
        }

    def latest_price_date(self, tickers, as_of):
        return as_of

    def price_history(self, *_):
        return None


@pytest.fixture(scope="module")
def supervisor(tmp_path_factory):
    team = build_team(tmp_path_factory.mktemp("d"), {"SEC 8-K": lambda: []})
    return ResearchSupervisor(
        planner=SupervisorPlanner(coverage=AllYears()), team=team
    )


def test_ids_are_unique():
    rows = [*questions.FIGURES, *questions.BEHAVIORS]
    assert len({item.id for item in rows}) == len(rows)


def test_answer_sheet_matches_the_questions():
    saved = read_csv(cli.ANSWERS)
    expected = blank_answer_rows()
    fixed = [name for name in ANSWER_COLUMNS if name not in {
        "your_answer", "filing_link",
    }]
    assert [[row[name] for name in fixed] for row in saved] == [
        [str(row[name]) for name in fixed] for row in expected
    ]
    for row in saved:
        parse_answer(row["your_answer"])


@pytest.mark.parametrize("item", questions.FIGURES, ids=lambda i: i.id)
def test_every_question_reaches_the_financial_agent(supervisor, item):
    plan = supervisor.planner.plan(
        SupervisorRequest(question=item.question, as_of=questions.AS_OF)
    )
    tasks = [t for t in plan.tasks if t.agent == AgentName.FINANCIAL]
    assert {ticker for t in tasks for ticker in t.tickers} == set(item.tickers)
    assert set(plan.fiscal_years.values()) == {item.fiscal_year}


@pytest.mark.parametrize(
    "text,value",
    [
        ("$1,234", "1234"), ("46.9%", "46.9"), ("(56)", "-56"),
        (" 2.65 ", "2.65"), ("", None), (None, None),
    ],
)
def test_answers_are_read_as_people_write_them(text, value):
    assert parse_answer(text) == (None if value is None else Decimal(value))


def test_text_answers_are_reported():
    with pytest.raises(ValueError):
        parse_answer("about 5")


@pytest.mark.parametrize(
    "actual,expected,unit,result",
    [
        ("416161.4", "416161", questions.MILLIONS, True),
        ("417000", "416161", questions.MILLIONS, False),
        ("46.91", "46.9", questions.PERCENT, True),
        ("47.2", "46.9", questions.PERCENT, False),
        ("1.00", "1.00", questions.PER_SHARE, True),
        ("1.01", "1.00", questions.PER_SHARE, False),
    ],
)
def test_tolerances(actual, expected, unit, result):
    assert matches(Decimal(actual), Decimal(expected), unit) is result


def test_scoring_end_to_end(supervisor, tmp_path, capsys):
    rows = blank_answer_rows()
    answers = {
        # Synthetic AMD FY2024: 300 x 0.8, and growth of 0.8 / 0.6 - 1.
        "Q13-AMD": "240",
        "Q15-AMD": "33.3%",
        "Q14-AMD": "9.99",
        # No synthetic data exists for Apple.
        "Q01-AAPL": "100",
    }
    for row in rows:
        row["your_answer"] = answers.get(row["id"], "")
    path = tmp_path / "answers.csv"
    write_csv(path, ANSWER_COLUMNS, rows)

    counts = cli.run(
        supervisor, path, tmp_path / "none.csv", tmp_path / "out.json"
    )
    assert counts == {
        "correct": 2, "wrong": 1, "missing": 1,
        "unlabeled": len(rows) - 4,
    }
    shown = capsys.readouterr().out
    assert "2 of 4 (50%" in shown
    assert "Q14-AMD wrong" in shown
    # Unlabeled rows must not reveal the system's answer.
    assert "Q16-AMD" not in shown
    assert "Handled correctly: 8 of 8" in shown


def test_unlabeled_answers_stay_hidden_in_the_saved_file(
    supervisor, tmp_path
):
    import json

    path = tmp_path / "answers.csv"
    write_csv(path, ANSWER_COLUMNS, blank_answer_rows())
    cli.run(supervisor, path, tmp_path / "x.csv", tmp_path / "out.json")
    saved = json.loads((tmp_path / "out.json").read_text())
    assert all(row["actual"] is None for row in saved["figures"])


def test_claim_judgments():
    rows = [
        {"id": str(i), "supported": value}
        for i, value in enumerate(["yes", "Y", "no", ""])
    ]
    assert score_claims(rows) == (2, 1, 1)
    with pytest.raises(ValueError):
        score_claims([{"id": "C01", "supported": "maybe"}])


def test_existing_judgments_are_not_overwritten(tmp_path):
    path = tmp_path / "claims.csv"
    path.write_text("mine")
    with pytest.raises(SystemExit):
        cli.collect_claims(None, path)
    assert path.read_text() == "mine"


def test_interval_is_wide_for_small_samples():
    low, high = interval(26, 26)
    assert 0.85 < low < 0.9 and high == 1.0
    assert interval(0, 0) is None
