from datetime import date

import pytest

from competitor.schemas import (
    FinancialPeerRequest,
)

from competitor.financial_engine import (
    FinancialPeerEngine,
)

from competitor.financial_schemas import (
    FinancialPeerResponse,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.taxonomy import (
    CompetitorStatus,
)


@pytest.fixture(scope="module")
def engine():

    return FinancialPeerEngine()


@pytest.fixture(scope="module")
def result(engine):

    return engine.analyze(
        FinancialPeerRequest(
            tickers=[
                "NVDA",
                "AMD",
                "MSFT",
                "GOOGL",
                "AAPL",
            ],
            fiscal_year=2025,
            as_of=date(2026, 11, 4),
            metrics=list(COMPETITOR_METRICS),
        )
    )


def test_execution_status(result):

    assert result.status in {
        CompetitorStatus.SUCCESS,
        CompetitorStatus.PARTIAL,
    }


def test_expected_metric_count(result):

    assert len(result.values) == 75


def test_nonzero_coverage(result):

    assert result.coverage_ratio > 0


def test_summary_count(result):

    assert len(result.summaries) == 15


def test_no_future_evidence(result):

    for source in result.evidence:

        assert source.available_date <= result.request.as_of

        assert source.observation_date <= result.request.as_of


def test_company_scope(result):

    for source in result.evidence:

        assert source.ticker in result.request.tickers


def test_evidence_integrity(result):

    evidence = {
        item.evidence_id: item
        for item in result.evidence
    }

    for item in result.values:

        if item.value is not None:

            assert item.evidence_ids

            for evidence_id in item.evidence_ids:

                assert evidence_id in evidence

                assert evidence[evidence_id].ticker == item.ticker


def test_finite_values(result):

    for item in result.values:

        if item.value is not None:

            assert item.value.is_finite()


def test_noncomparable_rankings_withheld(result):

    for summary in result.summaries:

        if not summary.comparable:

            assert summary.ranks == {}

            assert summary.cohort_median is None


def test_roundtrip(result):

    restored = FinancialPeerResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_missing_historical_year(engine):

    result = engine.analyze(
        FinancialPeerRequest(
            tickers=["NVDA", "AMD"],
            fiscal_year=2000,
            as_of=date(2026, 11, 4),
            metrics=["revenue"],
        )
    )

    assert result.status == CompetitorStatus.UNAVAILABLE

    assert result.coverage_ratio == 0


def test_metric_selection(engine):

    result = engine.analyze(
        FinancialPeerRequest(
            tickers=["NVDA", "AMD"],
            fiscal_year=2025,
            as_of=date(2026, 11, 4),
            metrics=["revenue"],
        )
    )

    assert len(result.values) == 2

    assert len(result.summaries) == 1


def test_revenue_positive(result):

    revenues = [
        item.value
        for item in result.values
        if item.metric == "revenue"
        and item.value is not None
    ]

    assert revenues

    assert all(value > 0 for value in revenues)


def test_historical_cutoff(engine):

    result = engine.analyze(
        FinancialPeerRequest(
            tickers=["NVDA", "AMD"],
            fiscal_year=2023,
            as_of=date(2024, 6, 30),
            metrics=["revenue", "operating_margin"],
        )
    )

    assert result.status != CompetitorStatus.FAILED

    for source in result.evidence:

        assert source.available_date <= date(
            2024, 6, 30
        )
