from datetime import date
from decimal import Decimal

import pytest

from risk.schemas import RiskResearchRequest

from risk.financial_engine import (
    FinancialRiskEngine,
    is_sec_source,
)

from risk.financial_specs import (
    FINANCIAL_CATEGORIES,
)

from risk.taxonomy import RiskSeverity

from risk.thresholds import (
    THRESHOLDS,
    classify_risk,
)


TICKERS = [
    "NVDA",
    "MSFT",
    "AAPL",
    "GOOGL",
    "AMD",
]


@pytest.fixture(scope="module")
def engine():

    return FinancialRiskEngine()


def request(tickers, **overrides):

    values = {
        "question": "Assess financial risk",
        "tickers": tickers,
        "as_of": date(2026, 11, 4),
        "start_date": date(2025, 1, 1),
        "end_date": date(2025, 12, 31),
        "fiscal_year": 2025,
        "categories": sorted(
            FINANCIAL_CATEGORIES,
            key=lambda category: category.value,
        ),
        "include_qualitative": False,
    }

    values.update(overrides)

    return RiskResearchRequest(**values)


@pytest.fixture(scope="module")
def all_results(engine):

    return engine.analyze(
        request(TICKERS)
    )


@pytest.mark.parametrize(
    "ticker",
    TICKERS,
)
def test_company_risk(engine, ticker):

    result = engine.analyze(
        request([ticker])
    )

    assert result.status.value in {
        "success",
        "partial",
    }, result.warnings

    assert len(result.indicators) == 10

    assert result.coverage.requested == 5

    assert result.evidence


def test_all_companies(all_results):

    assert len(all_results.indicators) == 50

    assert all_results.coverage.requested == 25


def test_no_future_evidence(all_results):

    for item in all_results.evidence:

        assert (
            item.observation_date
            <= all_results.request.as_of
        )

        assert (
            item.available_date
            <= all_results.request.as_of
        )


def test_company_scope(all_results):

    assert {
        item.ticker
        for item in all_results.evidence
    }.issubset(TICKERS)


def test_sec_source_integrity(all_results):

    assert all(
        is_sec_source(item.source_url)
        for item in all_results.evidence
    )


def test_evidence_ids_unique(all_results):

    ids = [
        item.evidence_id
        for item in all_results.evidence
    ]

    assert len(ids) == len(set(ids))


def test_classifications(all_results):

    for item in all_results.indicators:

        expected = classify_risk(
            item.value,
            THRESHOLDS[item.name],
        )

        assert item.severity == expected


def test_missing_liquidity_data(all_results):

    indicators = [
        item
        for item in all_results.indicators
        if item.name in {
            "current_ratio",
            "cash_ratio",
        }
    ]

    assert len(indicators) == 10

    assert all(
        item.severity == RiskSeverity.UNASSESSED
        for item in indicators
    )


def test_category_filter(engine):

    result = engine.analyze(
        request(
            ["NVDA"],
            categories=["profitability"],
        )
    )

    assert len(result.indicators) == 2

    assert result.coverage.requested == 1


def test_missing_fiscal_year(engine):

    result = engine.analyze(
        request(
            ["NVDA"],
            fiscal_year=None,
        )
    )

    assert result.status.value == "unavailable"

    assert result.coverage.assessed == 0


def test_future_filing_not_available(engine):

    result = engine.analyze(
        request(
            ["NVDA"],
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
            as_of=date(2024, 12, 31),
            fiscal_year=2024,
        )
    )

    # FY2024 may be available; all published
    # evidence must still satisfy the cutoff.

    assert result.status.value != "failed"

    assert all(
        item.available_date <= date(2024, 12, 31)
        for item in result.evidence
    )


def test_operating_margin_recalculation(all_results):

    evidence = {
        item.evidence_id: item
        for item in all_results.evidence
    }

    checked = 0

    for item in all_results.indicators:

        if (
            item.name != "operating_margin"
            or item.value is None
        ):

            continue

        values = {
            evidence[key].metadata["metric"]:
                Decimal(
                    evidence[key].metadata["value"]
                )
            for key in item.evidence_ids
        }

        expected = (
            values["operating_income"]
            / values["revenue"]
        )

        assert item.value == pytest.approx(
            float(expected)
        )

        checked += 1

    assert checked > 0


@pytest.mark.parametrize(
    "url",
    [
        "http://www.sec.gov/Archives/test",
        "https://example.com/Archives/test",
        "https://sec.gov.example.com/Archives/test",
        "https://www.sec.gov@evil.com/Archives/test",
        "https://www.sec.gov/other/test",
    ],
)
def test_invalid_source_urls(url):

    assert not is_sec_source(url)


def test_valid_source_url():

    assert is_sec_source(
        "https://www.sec.gov/Archives/edgar/data/123/test"
    )
