from datetime import date

import pytest

from agents.sec_schemas import (
    SECResearchResponse,
    SECResearchSource,
    SECResearchTelemetry,
)

from risk.schemas import RiskResearchRequest

from risk.qualitative_planner import (
    QualitativeRiskPlanner,
)

from risk.qualitative_engine import (
    QualitativeRiskEngine,
)

from risk.taxonomy import RiskSeverity


def make_request(**overrides):

    values = {
        "question": "Assess qualitative risks",
        "tickers": ["NVDA"],
        "start_date": date(2024, 1, 1),
        "end_date": date(2025, 12, 31),
        "as_of": date(2026, 11, 4),
        "categories": ["supply_chain"],
        "include_qualitative": True,
    }

    values.update(overrides)

    return RiskResearchRequest(**values)


class FakeSECResearchAgent:

    def __init__(self, mode="valid"):

        self.mode = mode

        self.calls = []

    def research(self, request):

        self.calls.append(request)

        ticker = request.tickers[0]

        source = SECResearchSource(
            evidence_id="E001",
            ticker=ticker,
            form="10-K",
            filing_date=date(2025, 2, 1),
            section_name="Risk Factors",
            source_url=(
                "https://www.sec.gov/"
                "Archives/edgar/data/123/test.htm"
            ),
            chunk_id="synthetic-chunk",
            document_id="synthetic-document",
            text=(
                "The company may experience "
                "supplier-related disruption."
            ),
        )

        response = SECResearchResponse(
            request_id="synthetic-request",
            question=request.question,
            tickers=[ticker],
            as_of=request.as_of,
            status="partial",
            claims=[{
                "claim": (
                    "The company may experience "
                    "supplier-related disruption."
                ),
                "evidence_ids": ["E001"],
            }],
            sources=[source],
            telemetry=SECResearchTelemetry(
                verification_performed=True,
                verified_claims=1,
            ),
        )

        if self.mode == "future":

            source.filing_date = date(2027, 1, 1)

        elif self.mode == "out_of_window":

            source.filing_date = date(2026, 1, 1)

        elif self.mode == "wrong_company":

            source.ticker = "AMD"

        elif self.mode == "invalid_url":

            source.source_url = (
                "https://example.com/fake.htm"
            )

        elif self.mode == "missing_citation":

            response.claims[0]["evidence_ids"] = [
                "UNKNOWN"
            ]

        elif self.mode == "unverified":

            response.telemetry.verification_performed = False

        elif self.mode == "incorrect_count":

            response.telemetry.verified_claims = 0

        elif self.mode == "wrong_cutoff":

            response.as_of = date(2027, 1, 1)

        elif self.mode == "wrong_question":

            response.question = "Different question"

        elif self.mode == "upstream_violation":

            response.telemetry.scope_violations = 1

        elif self.mode == "empty":

            response = SECResearchResponse(
                request_id="synthetic-empty",
                question=request.question,
                tickers=[ticker],
                as_of=request.as_of,
                status="insufficient_evidence",
            )

        elif self.mode == "failed":

            raise RuntimeError("Synthetic failure")

        return response


def test_planner_single_task():

    tasks = QualitativeRiskPlanner().plan(
        make_request()
    )

    assert len(tasks) == 1

    assert tasks[0].ticker == "NVDA"

    assert tasks[0].category.value == "supply_chain"


def test_planner_multiple_companies():

    tasks = QualitativeRiskPlanner().plan(
        make_request(
            tickers=["NVDA", "AMD"],
            categories=[
                "competitive",
                "supply_chain",
            ],
        )
    )

    assert len(tasks) == 4


def test_planner_ignores_quantitative_categories():

    tasks = QualitativeRiskPlanner().plan(
        make_request(
            categories=[
                "market",
                "liquidity",
                "technology",
            ]
        )
    )

    assert len(tasks) == 1

    assert tasks[0].category.value == "technology"


def test_qualitative_disabled():

    tasks = QualitativeRiskPlanner().plan(
        make_request(
            include_qualitative=False,
        )
    )

    assert tasks == []


def test_valid_disclosure():

    engine = QualitativeRiskEngine(
        agent=FakeSECResearchAgent()
    )

    result = engine.analyze(make_request())

    assert result.status.value == "partial"

    assert len(result.findings) == 1

    assert len(result.evidence) == 1

    assert result.disclosure_coverage.assessed == 1

    assert result.findings[0].severity == (
        RiskSeverity.UNASSESSED
    )


def test_preserve_conditional_language():

    result = QualitativeRiskEngine(
        agent=FakeSECResearchAgent()
    ).analyze(make_request())

    assert "may experience" in (
        result.findings[0].claim
    )


def test_window_cutoff_propagation():

    agent = FakeSECResearchAgent()

    engine = QualitativeRiskEngine(agent=agent)

    engine.analyze(make_request())

    assert agent.calls[0].as_of == date(
        2025, 12, 31
    )


def test_task_budget():

    agent = FakeSECResearchAgent()

    engine = QualitativeRiskEngine(agent=agent)

    result = engine.analyze(
        make_request(
            tickers=["NVDA", "AMD"],
            categories=[
                "competitive",
                "supply_chain",
            ],
        ),
        max_tasks=1,
    )

    assert len(agent.calls) == 1

    assert result.disclosure_coverage.requested == 4

    assert result.disclosure_coverage.assessed == 1

    assert result.disclosure_coverage.coverage_ratio == 0.25


@pytest.mark.parametrize(
    "mode",
    [
        "future",
        "out_of_window",
        "wrong_company",
        "invalid_url",
        "missing_citation",
        "unverified",
        "incorrect_count",
        "wrong_cutoff",
        "wrong_question",
        "upstream_violation",
    ],
)
def test_integrity_block(mode):

    engine = QualitativeRiskEngine(
        agent=FakeSECResearchAgent(mode)
    )

    result = engine.analyze(make_request())

    assert result.status.value == "blocked"

    assert not result.findings

    assert not result.evidence

    assert result.disclosure_coverage.assessed == 0


def test_insufficient_evidence():

    result = QualitativeRiskEngine(
        agent=FakeSECResearchAgent("empty")
    ).analyze(make_request())

    assert result.status.value == "unavailable"

    assert not result.findings


def test_execution_failure():

    result = QualitativeRiskEngine(
        agent=FakeSECResearchAgent("failed")
    ).analyze(make_request())

    assert result.status.value == "failed"

    assert not result.findings


def test_stable_evidence_identity():

    engine = QualitativeRiskEngine(
        agent=FakeSECResearchAgent()
    )

    first = engine.analyze(make_request())

    second = engine.analyze(make_request())

    assert (
        first.evidence[0].evidence_id
        == second.evidence[0].evidence_id
    )


@pytest.mark.parametrize(
    "budget",
    [0, 26, -1, True],
)
def test_invalid_budget(budget):

    engine = QualitativeRiskEngine(
        agent=FakeSECResearchAgent()
    )

    with pytest.raises(ValueError):

        engine.analyze(
            make_request(),
            max_tasks=budget,
        )


def test_invalid_mode():

    engine = QualitativeRiskEngine(
        agent=FakeSECResearchAgent()
    )

    with pytest.raises(ValueError):

        engine.analyze(
            make_request(),
            mode="unknown",
        )
