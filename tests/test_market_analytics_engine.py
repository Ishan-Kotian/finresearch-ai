import numpy as np
import pandas as pd
import pytest

from market.history_store import (
    HistoricalMarketStore,
)

from market.analytics_engine import (
    MarketAnalyticsEngine,
)

from market.analytics_schemas import (
    MarketAnalyticsRequest,
)


@pytest.fixture
def engine():

    dates = pd.bdate_range(
        "2024-01-01",
        periods=300,
    )

    prices = (
        100
        + np.arange(300) * 0.1
        + np.sin(np.arange(300)) * 2
    )

    frame = pd.DataFrame({

        "ticker": "NVDA",

        "date": dates,

        "open": prices,

        "high": prices + 1,

        "low": prices - 1,

        "close": prices,

        "adj_close": prices,

        "volume": 1000000,
    })

    return MarketAnalyticsEngine(
        HistoricalMarketStore(frame)
    )


def make_request(**updates):

    payload = {

        "ticker": "NVDA",

        "start_date": "2024-01-01",

        "end_date": "2025-02-21",

        "as_of": "2026-11-04",
    }

    payload.update(updates)

    return MarketAnalyticsRequest(
        **payload
    )


def test_market_analysis(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.metrics is not None

    assert result.total_observations == 300

    assert result.return_observations == 299


def test_metrics_are_finite(engine):

    result = engine.analyze(
        make_request()
    )

    for value in (
        result.metrics.model_dump().values()
    ):

        if value is not None:

            assert np.isfinite(value)


def test_missing_company(engine):

    result = engine.analyze(
        make_request(ticker="AMD")
    )

    assert result.status.value == "unavailable"

    assert result.metrics is None


def test_single_observation(engine):

    result = engine.analyze(

        make_request(
            end_date="2024-01-01"
        )
    )

    assert result.status.value == "unavailable"


def test_short_history(engine):

    result = engine.analyze(

        make_request(
            end_date="2024-01-05"
        )
    )

    assert result.status.value == "partial"

    assert result.metrics.cagr is None

    assert result.metrics.annualized_return is None

    assert result.metrics.historical_var is None


def test_cutoff(engine):

    result = engine.analyze(

        make_request(

            end_date="2024-06-28",

            as_of="2024-06-28",
        )
    )

    assert result.last_observation <= (
        result.request.as_of
    )


def test_risk_free_rate_effect(engine):

    zero = engine.analyze(
        make_request(risk_free_rate=0)
    )

    positive = engine.analyze(
        make_request(risk_free_rate=0.05)
    )

    assert positive.metrics.sharpe_ratio < (
        zero.metrics.sharpe_ratio
    )


def test_drawdown_bounds(engine):

    result = engine.analyze(
        make_request()
    )

    assert -1 <= (
        result.metrics.maximum_drawdown
    ) <= 0


def test_tail_risk_ordering(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.metrics.expected_shortfall >= (
        result.metrics.historical_var
    )


def test_invalid_risk_free_rate():

    with pytest.raises(ValueError):

        make_request(
            risk_free_rate=-1
        )


def test_invalid_confidence():

    with pytest.raises(ValueError):

        make_request(
            confidence_level=1.0
        )


def test_partial_dataset_coverage(engine):

    result = engine.analyze(

        make_request(
            end_date="2026-01-01"
        )
    )

    assert result.status.value == "partial"
