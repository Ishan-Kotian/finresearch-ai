from datetime import date

import pytest

from risk.schemas import RiskResearchRequest

from risk.market_engine import MarketRiskEngine

from risk.market_evidence import (
    observations_sha256,
)

from risk.taxonomy import RiskSeverity

from market.schemas import MarketHistoryRequest


TICKERS = [
    "NVDA",
    "MSFT",
    "AAPL",
    "GOOGL",
    "AMD",
]


def make_request(tickers, **overrides):

    values = {
        "question": "Assess historical market risk",
        "tickers": tickers,
        "start_date": date(2024, 1, 1),
        "end_date": date(2024, 12, 31),
        "as_of": date(2026, 11, 4),
        "categories": ["market", "tail_risk"],
        "include_qualitative": False,
    }

    values.update(overrides)

    return RiskResearchRequest(**values)


@pytest.fixture(scope="module")
def engine():

    return MarketRiskEngine()


@pytest.fixture(scope="module")
def result(engine):

    return engine.analyze(
        make_request(TICKERS)
    )


@pytest.mark.parametrize(
    "ticker",
    TICKERS,
)
def test_company_assessment(engine, ticker):

    response = engine.analyze(
        make_request([ticker])
    )

    assert response.status.value not in {
        "failed",
        "blocked",
    }, response.warnings

    assert len(response.indicators) == 4

    assert response.coverage.requested == 2


def test_all_company_indicators(result):

    assert len(result.indicators) == 20

    assert result.coverage.requested == 10


def test_evidence_scope(result):

    assert {
        item.ticker
        for item in result.evidence
    }.issubset(TICKERS)


def test_evidence_cutoff(result):

    for item in result.evidence:

        assert (
            item.observation_date
            <= result.request.end_date
        )

        assert item.available_date is None


def test_evidence_hashes(result):

    for item in result.evidence:

        assert len(
            item.metadata["artifact_sha256"]
        ) == 64

        assert len(
            item.metadata["observations_sha256"]
        ) == 64


def test_calendar_complete(result):

    for item in result.evidence:

        assert item.metadata[
            "calendar_complete"
        ]


def test_category_filter(engine):

    response = engine.analyze(
        make_request(
            ["NVDA"],
            categories=["market"],
        )
    )

    assert len(response.indicators) == 2

    assert response.coverage.requested == 1


def test_short_window(engine):

    response = engine.analyze(
        make_request(
            ["NVDA"],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 1, 5),
        )
    )

    assert response.status.value == "unavailable"

    assert all(
        item.severity == RiskSeverity.UNASSESSED
        for item in response.indicators
    )


def test_missing_history(engine):

    response = engine.analyze(
        make_request(
            ["NVDA"],
            start_date=date(2010, 1, 1),
            end_date=date(2010, 12, 31),
        )
    )

    assert response.status.value == "unavailable"

    assert response.coverage.assessed == 0


def test_reproducible_observation_hash(engine):

    request = MarketHistoryRequest(
        ticker="NVDA",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
        as_of=date(2026, 11, 4),
    )

    first = engine.store.retrieve(request)

    second = engine.store.retrieve(request)

    assert observations_sha256(
        first.observations
    ) == observations_sha256(
        second.observations
    )


class ModifiedStore:

    def __init__(self, original, mode):

        self.original = original

        self.mode = mode

    def retrieve(self, request):

        result = self.original.retrieve(
            request
        )

        if self.mode == "future":

            result.observations[-1].date = date(
                2027, 1, 1
            )

            result.last_observation = date(
                2027, 1, 1
            )

        elif self.mode == "wrong_company":

            result.observations[0].ticker = "AMD"

        elif self.mode == "missing_session":

            result.observations.pop(10)

            result.total_observations -= 1

        elif self.mode == "invalid_price":

            result.observations[0].adj_close = -10

        elif self.mode == "count_mismatch":

            result.total_observations += 1

        return result


@pytest.mark.parametrize(
    "mode",
    [
        "future",
        "wrong_company",
        "invalid_price",
        "count_mismatch",
    ],
)
def test_integrity_failures(engine, mode):

    modified = MarketRiskEngine(
        store=ModifiedStore(
            engine.store,
            mode,
        )
    )

    response = modified.analyze(
        make_request(["NVDA"])
    )

    assert response.status.value == "blocked"

    assert not response.evidence

    assert not response.indicators


def test_missing_session_withholds_risk(engine):

    modified = MarketRiskEngine(
        store=ModifiedStore(
            engine.store,
            "missing_session",
        )
    )

    response = modified.analyze(
        make_request(["NVDA"])
    )

    assert response.status.value == "unavailable"

    assert response.coverage.assessed == 0

    assert not response.evidence


def test_tail_risk_consistency(result):

    for ticker in TICKERS:

        values = {
            item.name: item.value
            for item in result.indicators
            if item.ticker == ticker
        }

        var = values.get("historical_var")

        es = values.get("expected_shortfall")

        if var is not None and es is not None:

            assert es >= var - 1e-12
