from datetime import date

import pytest

from risk.schemas import (
    RiskResearchRequest,
    RiskAssessmentResponse,
    RiskIndicator,
    RiskEvidence,
)

from risk.qualitative_schemas import (
    QualitativeRiskResponse,
    QualitativeRiskFinding,
)

from risk.taxonomy import (
    CATEGORY_EVIDENCE_TYPES,
)

from risk.unified_schemas import make_coverage

from risk.unified_engine import UnifiedRiskEngine

from risk.unified_evidence import (
    merge_records,
    UnifiedRiskIntegrityError,
)


def make_request(**overrides):

    values = {
        "question": "Assess company risk",
        "tickers": ["NVDA"],
        "fiscal_year": 2025,
        "start_date": date(2024, 1, 1),
        "end_date": date(2025, 12, 31),
        "as_of": date(2026, 11, 4),
        "categories": [
            "profitability",
            "market",
            "supply_chain",
        ],
        "include_qualitative": True,
    }

    values.update(overrides)

    return RiskResearchRequest(**values)


class FakeQuantitativeEngine:

    def __init__(self, behavior="valid"):

        self.behavior = behavior

        self.calls = []

    def analyze(self, request):

        self.calls.append(request)

        if self.behavior == "exception":
            raise RuntimeError("Synthetic failure")

        requested = (
            len(request.tickers)
            * len(request.categories)
        )

        if self.behavior in {
            "failed",
            "blocked",
            "unavailable",
        }:

            return RiskAssessmentResponse(
                request=request,
                status=self.behavior,
                coverage=make_coverage(
                    requested,
                    0,
                ),
            )

        indicators = []

        evidence = []

        for ticker in request.tickers:

            for category in request.categories:

                source = RiskEvidence(
                    evidence_id=(
                        f"{ticker}:{category.value}:source"
                    ),
                    ticker=ticker,
                    source_type=(
                        CATEGORY_EVIDENCE_TYPES[category]
                    ),
                    source_name="Synthetic evidence",
                    observation_date=date(2025, 6, 1),
                    available_date=date(2025, 7, 1),
                )

                evidence.append(source)

                indicators.append(
                    RiskIndicator(
                        indicator_id=(
                            f"{ticker}:{category.value}"
                        ),
                        ticker=ticker,
                        category=category,
                        name="synthetic_metric",
                        value=0.25,
                        unit="ratio",
                        severity="moderate",
                        rationale="Synthetic classification",
                        evidence_ids=[
                            source.evidence_id
                        ],
                    )
                )

        response = RiskAssessmentResponse(
            request=request,
            status="success",
            indicators=indicators,
            evidence=evidence,
            coverage=make_coverage(
                requested,
                requested,
            ),
        )

        if self.behavior == "future":

            response.evidence[0].observation_date = (
                date(2027, 1, 1)
            )

        elif self.behavior == "wrong_company":

            response.evidence[0].ticker = "AMD"

        elif self.behavior == "missing_citation":

            response.indicators[0].evidence_ids = [
                "UNKNOWN"
            ]

        elif self.behavior == "wrong_request":

            response.request.question = (
                "Different research question"
            )

        elif self.behavior == "duplicate":

            response.evidence.append(
                response.evidence[0]
            )

        return response


class FakeQualitativeEngine:

    def __init__(self):

        self.calls = []

    def analyze(
        self,
        request,
        mode="fast",
        max_tasks=5,
    ):

        self.calls.append(request)

        findings = []

        evidence = []

        pairs = [
            (ticker, category)
            for category in request.categories
            for ticker in request.tickers
        ]

        for ticker, category in pairs[:max_tasks]:

            source = RiskEvidence(
                evidence_id=f"SEC:{ticker}",
                ticker=ticker,
                source_type="sec",
                source_name="Synthetic SEC filing",
                observation_date=date(2025, 2, 1),
                available_date=date(2025, 2, 1),
                source_url=(
                    "https://www.sec.gov/"
                    "Archives/edgar/data/123/test.htm"
                ),
                excerpt="The company may face disruptions.",
            )

            if source.evidence_id not in {
                item.evidence_id
                for item in evidence
            }:

                evidence.append(source)

            findings.append(
                QualitativeRiskFinding(
                    finding_id=(
                        f"{ticker}:{category.value}:finding"
                    ),
                    ticker=ticker,
                    category=category,
                    claim="The company may face disruptions.",
                    evidence_ids=[
                        source.evidence_id
                    ],
                )
            )

        return QualitativeRiskResponse(
            request=request,
            status="partial",
            findings=findings,
            evidence=evidence,
            disclosure_coverage=make_coverage(
                len(pairs),
                len(findings),
            ),
        )


def make_engine(
    financial="valid",
    market="valid",
):

    return UnifiedRiskEngine(
        financial_engine=FakeQuantitativeEngine(
            financial
        ),
        market_engine=FakeQuantitativeEngine(
            market
        ),
        qualitative_engine=FakeQualitativeEngine(),
    )


def test_all_domains():

    result = make_engine().analyze(
        make_request()
    )

    assert result.status.value == "partial"

    assert len(result.indicators) == 2

    assert len(result.findings) == 1

    assert len(result.evidence) == 3

    assert len(result.executions) == 3


def test_separate_coverage():

    result = make_engine().analyze(
        make_request()
    )

    assert result.quantitative_coverage.requested == 2

    assert result.quantitative_coverage.assessed == 2

    assert result.qualitative_coverage.requested == 1

    assert result.qualitative_coverage.assessed == 1


def test_quantitative_only():

    engine = make_engine()

    result = engine.analyze(
        make_request(
            include_qualitative=False,
        )
    )

    assert result.status.value == "success"

    assert not result.findings

    assert not engine.engines["qualitative"].calls


def test_market_only():

    engine = make_engine()

    result = engine.analyze(
        make_request(
            categories=["market"],
        )
    )

    assert result.status.value == "success"

    assert len(result.executions) == 1

    assert not engine.engines["financial"].calls


def test_qualitative_only():

    result = make_engine().analyze(
        make_request(
            categories=["supply_chain"],
        )
    )

    assert result.status.value == "partial"

    assert not result.indicators

    assert result.quantitative_coverage.requested == 0


def test_company_isolation():

    result = make_engine().analyze(
        make_request(
            tickers=["NVDA", "AMD"],
        )
    )

    assert len(result.companies) == 2

    for profile in result.companies:

        assert all(
            key.startswith(profile.ticker)
            for key in profile.indicator_ids
        )


def test_qualitative_budget():

    result = make_engine().analyze(
        make_request(
            tickers=["NVDA", "AMD"],
        ),
        max_qualitative_tasks=1,
    )

    assert result.qualitative_coverage.requested == 2

    assert result.qualitative_coverage.assessed == 1


@pytest.mark.parametrize(
    "behavior",
    [
        "future",
        "wrong_company",
        "missing_citation",
        "wrong_request",
        "duplicate",
        "blocked",
        "failed",
        "exception",
    ],
)
def test_financial_integrity_blocks(behavior):

    result = make_engine(
        financial=behavior
    ).analyze(make_request())

    assert result.status.value == "blocked"

    assert not result.indicators

    assert not result.findings

    assert not result.evidence


@pytest.mark.parametrize(
    "behavior",
    [
        "future",
        "wrong_company",
        "missing_citation",
        "wrong_request",
        "duplicate",
        "blocked",
    ],
)
def test_market_integrity_blocks(behavior):

    result = make_engine(
        market=behavior
    ).analyze(make_request())

    assert result.status.value == "blocked"

    assert not result.indicators

    assert not result.evidence


@pytest.mark.parametrize(
    "behavior",
    ["failed", "exception", "unavailable"],
)
def test_market_failure_preserves_financial(behavior):

    result = make_engine(
        market=behavior
    ).analyze(
        make_request(
            include_qualitative=False,
        )
    )

    assert result.status.value == "partial"

    assert len(result.indicators) == 1


def test_identical_evidence_deduplication():

    source = RiskEvidence(
        evidence_id="TEST",
        ticker="NVDA",
        source_type="market",
        source_name="Synthetic source",
        observation_date=date(2025, 1, 1),
    )

    target = {}

    merge_records(
        target,
        [source, source.model_copy(deep=True)],
        "evidence_id",
    )

    assert len(target) == 1


def test_conflicting_evidence():

    source = RiskEvidence(
        evidence_id="TEST",
        ticker="NVDA",
        source_type="market",
        source_name="Synthetic source",
        observation_date=date(2025, 1, 1),
    )

    conflicting = source.model_copy(
        update={
            "source_name": "Different source",
        }
    )

    target = {}

    with pytest.raises(UnifiedRiskIntegrityError):

        merge_records(
            target,
            [source, conflicting],
            "evidence_id",
        )


def test_all_unavailable():

    result = make_engine(
        financial="unavailable",
        market="unavailable",
    ).analyze(
        make_request(
            include_qualitative=False,
        )
    )

    assert result.status.value == "unavailable"


def test_request_not_mutated():

    request = make_request()

    original = request.model_dump()

    make_engine().analyze(request)

    assert request.model_dump() == original


@pytest.mark.parametrize(
    "budget",
    [0, -1, 26, True],
)
def test_invalid_budget(budget):

    with pytest.raises(ValueError):

        make_engine().analyze(
            make_request(),
            max_qualitative_tasks=budget,
        )


def test_invalid_mode():

    with pytest.raises(ValueError):

        make_engine().analyze(
            make_request(),
            mode="invalid",
        )
