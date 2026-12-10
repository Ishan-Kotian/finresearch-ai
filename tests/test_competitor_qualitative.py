from datetime import date

import pytest

from pydantic import ValidationError

from agents.sec_schemas import (
    SECResearchResponse,
    SECResearchSource,
    SECResearchTelemetry,
)

from competitor.qualitative_schemas import (
    QualitativePeerRequest,
    QualitativePeerResponse,
)

from competitor.qualitative_taxonomy import (
    CompetitiveDimension,
    QualitativeTaskStatus,
)

from competitor.qualitative_planner import (
    build_research_plan,
)

from competitor.qualitative_engine import (
    QualitativeCompetitorEngine,
)

from competitor.taxonomy import CompetitorStatus


def make_request(**overrides):

    arguments = {

        "tickers": ["NVDA", "AMD"],

        "as_of": date(2026, 11, 4),

        "start_date": date(2024, 1, 1),

        "dimensions": [

            "competitive_advantages",

            "competitive_threats",
        ],

        "max_tasks": 4,
    }

    arguments.update(overrides)

    return QualitativePeerRequest(**arguments)


class FakeSECAgent:

    def __init__(self, behavior="valid"):

        self.behavior = behavior

        self.calls = []

    def research(self, request):

        self.calls.append(request)

        ticker = request.tickers[0]

        source = SECResearchSource(

            evidence_id="E0001",

            ticker=ticker,

            form="10-K",

            filing_date=date(2025, 2, 20),

            section_name="Business",

            source_url=(
                "https://www.sec.gov/Archives/"
                "edgar/data/123/example.htm"
            ),

            chunk_id=f"{ticker}-chunk-1",

            document_id=f"{ticker}-doc-1",

            text=(
                "The company describes product "
                "development and competition."
            ),
        )

        claims = [

            {
                "claim": (
                    f"{ticker} describes competition "
                    "and product development."
                ),

                "evidence_ids": ["E0001"],
            }
        ]

        response = SECResearchResponse(

            request_id="test-request",

            question=request.question,

            tickers=request.tickers,

            as_of=request.as_of,

            status="partial",

            claims=claims,

            sources=[source],

            telemetry=SECResearchTelemetry(

                verification_performed=True,

                verified_claims=1,

                total_sources=1,
            ),
        )

        if self.behavior == "future":

            source.filing_date = date(2027, 1, 1)

        elif self.behavior == "wrong_company":

            source.ticker = "AAPL"

        elif self.behavior == "unverified":

            response.telemetry.verification_performed = False

        elif self.behavior == "invalid_citation":

            response.claims[0]["evidence_ids"] = [
                "MISSING"
            ]

        elif self.behavior == "invalid_url":

            source.source_url = "https://example.com"

        elif self.behavior == "wrong_cutoff":

            response.as_of = date(2027, 1, 1)

        elif self.behavior == "insufficient":

            response.status = "insufficient_evidence"

            response.claims = []

            response.sources = []

        elif self.behavior == "failed":

            raise RuntimeError("Synthetic model failure")

        elif self.behavior == "duplicate_claim":

            response.claims.append(
                response.claims[0].copy()
            )

        elif self.behavior == "old_filing":

            source.filing_date = date(2020, 1, 1)

        elif self.behavior == "wrong_question":

            response.question = "Unrelated question"

        return response


@pytest.fixture
def result():

    return QualitativeCompetitorEngine(

        agent=FakeSECAgent(),

    ).analyze(make_request())


def test_request_normalization():

    request = make_request(
        tickers=["nvda", "amd"]
    )

    assert request.tickers == [
        "NVDA",
        "AMD",
    ]


@pytest.mark.parametrize(
    "tickers",
    [
        [],
        ["NVDA", "nvda"],
        ["UNKNOWN"],
    ],
)
def test_invalid_company_scope(tickers):

    with pytest.raises(ValidationError):

        make_request(tickers=tickers)


def test_invalid_date_range():

    with pytest.raises(ValidationError):

        make_request(
            start_date=date(2027, 1, 1)
        )


def test_duplicate_dimensions():

    with pytest.raises(ValidationError):

        make_request(
            dimensions=[
                "competitive_threats",
                "competitive_threats",
            ]
        )


def test_balanced_research_plan():

    tasks = build_research_plan(
        make_request()
    )

    assert len(tasks) == 4

    assert [
        item.ticker for item in tasks
    ] == [
        "NVDA",
        "AMD",
        "NVDA",
        "AMD",
    ]


def test_complete_evidence_coverage(result):

    assert result.requested_tasks == 4

    assert result.executed_tasks == 4

    assert result.covered_tasks == 4

    assert result.evidence_coverage == 1

    assert result.status == CompetitorStatus.PARTIAL


def test_evidence_deduplication(result):

    assert len(result.findings) == 4

    assert len(result.evidence) == 2


def test_evidence_scope(result):

    sources = {
        item.evidence_id: item
        for item in result.evidence
    }

    for finding in result.findings:

        for evidence_id in finding.evidence_ids:

            assert sources[evidence_id].ticker == (
                finding.ticker
            )


def test_swot_mapping(result):

    for finding in result.findings:

        if finding.dimension == (
            CompetitiveDimension.COMPETITIVE_ADVANTAGES
        ):

            assert finding.swot_category.value == "strength"

        else:

            assert finding.swot_category.value == "threat"


def test_budget_enforcement():

    agent = FakeSECAgent()

    result = QualitativeCompetitorEngine(

        agent=agent,

    ).analyze(
        make_request(max_tasks=2)
    )

    assert len(agent.calls) == 2

    assert result.executed_tasks == 2

    assert result.covered_tasks == 2

    assert result.evidence_coverage == 0.5

    assert sum(

        item.status
        == QualitativeTaskStatus.NOT_EXECUTED

        for item in result.tasks

    ) == 2


@pytest.mark.parametrize(
    "behavior",
    [
        "future",
        "wrong_company",
        "unverified",
        "invalid_citation",
        "invalid_url",
        "wrong_cutoff",
        "old_filing",
        "wrong_question",
    ],
)
def test_invalid_evidence_blocked(behavior):

    result = QualitativeCompetitorEngine(

        agent=FakeSECAgent(behavior),

    ).analyze(make_request())

    assert result.status == CompetitorStatus.BLOCKED

    assert result.findings == []

    assert result.evidence == []

    assert result.covered_tasks == 0


def test_insufficient_evidence():

    result = QualitativeCompetitorEngine(

        agent=FakeSECAgent("insufficient"),

    ).analyze(make_request())

    assert result.status == CompetitorStatus.UNAVAILABLE

    assert result.findings == []


def test_model_failure():

    result = QualitativeCompetitorEngine(

        agent=FakeSECAgent("failed"),

    ).analyze(make_request())

    assert result.status == CompetitorStatus.FAILED

    assert result.findings == []


def test_duplicate_claim_removal():

    result = QualitativeCompetitorEngine(

        agent=FakeSECAgent("duplicate_claim"),

    ).analyze(make_request())

    assert len(result.findings) == 4


def test_stable_evidence_ids(result):

    repeated = QualitativeCompetitorEngine(

        agent=FakeSECAgent(),

    ).analyze(make_request())

    assert repeated.evidence == result.evidence

    assert repeated.findings == result.findings


def test_json_roundtrip(result):

    restored = QualitativePeerResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_tampered_coverage(result):

    payload = result.model_dump(mode="python")

    payload["covered_tasks"] = 0

    with pytest.raises(ValidationError):

        QualitativePeerResponse.model_validate(
            payload
        )


def test_tampered_citation(result):

    payload = result.model_dump(mode="python")

    payload["findings"][0]["evidence_ids"] = [
        "INVALID"
    ]

    with pytest.raises(ValidationError):

        QualitativePeerResponse.model_validate(
            payload
        )


def test_tampered_future_evidence(result):

    payload = result.model_dump(mode="python")

    payload["evidence"][0]["filing_date"] = (
        date(2027, 1, 1)
    )

    with pytest.raises(ValidationError):

        QualitativePeerResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "raw_status, expected_status",
    [
        ("partial", CompetitorStatus.PARTIAL),
        ("success", CompetitorStatus.PARTIAL),
        ("insufficient_evidence", CompetitorStatus.UNAVAILABLE),
        ("blocked", CompetitorStatus.BLOCKED),
        ("clarification_required", CompetitorStatus.BLOCKED),
        ("failed", CompetitorStatus.FAILED),
        ("invalid_status", CompetitorStatus.FAILED),
    ],
)
def test_upstream_status_normalization(
    raw_status,
    expected_status,
):

    class StringStatusAgent(FakeSECAgent):

        def research(self, request):

            response = super().research(request)

            response.status = raw_status

            if raw_status not in {"success", "partial"}:

                response.claims = []

                response.sources = []

            return response

    result = QualitativeCompetitorEngine(

        agent=StringStatusAgent(),

    ).analyze(make_request())

    assert result.status == expected_status

    if raw_status not in {"success", "partial"}:

        assert result.findings == []

        assert result.evidence == []

        assert result.covered_tasks == 0
