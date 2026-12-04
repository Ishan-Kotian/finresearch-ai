import numpy as np
import pandas as pd
import pytest

from market.history_store import HistoricalMarketStore

from market.comparison_engine import (
    MarketComparisonEngine,
)

from market.comparison_schemas import (
    MarketComparisonRequest,
)


@pytest.fixture
def engine():

    dates = pd.bdate_range(
        "2024-01-01",
        periods=400,
    )

    frames = []

    for i, ticker in enumerate([
        "NVDA", "MSFT", "AAPL"
    ]):

        prices = (

            100

            + np.arange(400) * 0.1

            + np.sin(
                np.arange(400) + i
            ) * 3
        )

        frames.append(pd.DataFrame({

            "ticker": ticker,

            "date": dates,

            "open": prices,

            "high": prices + 1,

            "low": prices - 1,

            "close": prices,

            "adj_close": prices,

            "volume": 1000000,
        }))

    return MarketComparisonEngine(

        HistoricalMarketStore(
            pd.concat(
                frames,
                ignore_index=True,
            )
        )
    )


def make_request(**updates):

    payload = {

        "tickers": [
            "NVDA", "MSFT", "AAPL"
        ],

        "start_date": "2024-01-01",

        "end_date": "2024-12-31",

        "as_of": "2024-12-31",

        "benchmark_ticker": "MSFT",
    }

    payload.update(updates)

    return MarketComparisonRequest(
        **payload
    )


def test_comparison(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.status.value == "success"

    assert len(
        result.company_statistics
    ) == 3

    assert result.portfolio is not None


def test_correlation_diagonal(engine):

    result = engine.analyze(
        make_request()
    )

    for ticker in result.request.tickers:

        assert result.correlation_matrix[
            ticker
        ][ticker] == pytest.approx(1)


def test_equal_weights(engine):

    result = engine.analyze(
        make_request()
    )

    assert all(

        weight == pytest.approx(1 / 3)

        for weight in (
            result.portfolio.weights.values()
        )
    )


def test_risk_attribution(engine):

    result = engine.analyze(
        make_request()
    )

    assert sum(

        result.portfolio
        .percentage_risk_contributions
        .values()

    ) == pytest.approx(1)


def test_cutoff(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.last_observation <= (
        result.request.as_of
    )


def test_company_scope(engine):

    result = engine.analyze(
        make_request()
    )

    assert {
        item.ticker
        for item in result.company_statistics
    } == set(result.request.tickers)


def test_missing_company(engine):

    result = engine.analyze(

        make_request(

            tickers=["NVDA", "AMD"],

            benchmark_ticker=None,
        )
    )

    assert result.status.value == "unavailable"

    assert result.portfolio is None


def test_short_period(engine):

    result = engine.analyze(

        make_request(

            end_date="2024-01-05",
        )
    )

    assert result.status.value == "unavailable"


def test_duplicate_tickers():

    with pytest.raises(ValueError):

        make_request(
            tickers=["NVDA", "NVDA"]
        )


def test_invalid_benchmark():

    with pytest.raises(ValueError):

        make_request(
            benchmark_ticker="AMD"
        )


def test_invalid_weight_sum():

    with pytest.raises(ValueError):

        make_request(

            weights={

                "NVDA": 0.5,

                "MSFT": 0.5,

                "AAPL": 0.5,
            }
        )


def test_negative_weights():

    with pytest.raises(ValueError):

        make_request(

            weights={

                "NVDA": 0.8,

                "MSFT": 0.4,

                "AAPL": -0.2,
            }
        )


def test_future_end_date():

    with pytest.raises(ValueError):

        make_request(
            end_date="2025-01-01"
        )


def test_future_prices_invariance(engine):

    request = make_request()

    original = engine.analyze(request)

    data = engine.store.data.copy()

    future = data["date"] > pd.Timestamp(
        request.as_of
    )

    for column in [
        "open", "high", "low",
        "close", "adj_close"
    ]:

        data.loc[future, column] *= 100

    modified = MarketComparisonEngine(

        HistoricalMarketStore(data)

    ).analyze(request)

    assert original.portfolio == modified.portfolio

    assert (
        original.correlation_matrix
        == modified.correlation_matrix
    )


def test_missing_session_alignment(engine):

    data = engine.store.data.copy()

    mask = (

        data["ticker"].eq("NVDA")

        & data["date"].eq(
            pd.Timestamp("2024-06-03")
        )
    )

    modified = MarketComparisonEngine(

        HistoricalMarketStore(
            data.loc[~mask].copy()
        )
    )

    result = modified.analyze(
        make_request()
    )

    assert result.status.value == "partial"

    assert result.dropped_observations[
        "MSFT"
    ] == 1


def test_custom_weights(engine):

    weights = {

        "NVDA": 0.6,

        "MSFT": 0.3,

        "AAPL": 0.1,
    }

    result = engine.analyze(

        make_request(weights=weights)
    )

    assert result.portfolio.weights == weights


def test_no_benchmark(engine):

    result = engine.analyze(

        make_request(
            benchmark_ticker=None
        )
    )

    assert all(

        item.beta is None

        for item in result.company_statistics
    )
