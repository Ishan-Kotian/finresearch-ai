import numpy as np
import pandas as pd
import pytest

from market.history_store import (
    HistoricalMarketStore,
)

from market.technical_engine import (
    TechnicalIndicatorEngine,
    INDICATOR_FIELDS,
)

from market.technical_schemas import (
    TechnicalIndicatorRequest,
)


@pytest.fixture
def engine():

    dates = pd.bdate_range(
        "2024-01-01",
        periods=400,
    )

    prices = (
        100
        + np.arange(400) * 0.2
        + np.sin(np.arange(400)) * 3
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

    return TechnicalIndicatorEngine(
        HistoricalMarketStore(frame)
    )


def make_request(**updates):

    payload = {

        "ticker": "NVDA",

        "start_date": "2025-03-03",

        "end_date": "2025-04-30",

        "as_of": "2026-11-04",
    }

    payload.update(updates)

    return TechnicalIndicatorRequest(
        **payload
    )


def test_snapshot(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.status.value == "success"

    assert result.snapshot is not None

    assert result.available_indicators == len(
        INDICATOR_FIELDS
    )


def test_warmup(engine):

    result = engine.analyze(
        make_request()
    )

    assert result.warmup_observations >= 252

    assert result.snapshot.sma_200 is not None


def test_snapshot_only(engine):

    result = engine.analyze(
        make_request()
    )

    assert not result.history


def test_history(engine):

    result = engine.analyze(
        make_request(include_history=True)
    )

    assert len(result.history) == (
        result.total_observations
    )


def test_history_date_scope(engine):

    request = make_request(
        include_history=True
    )

    result = engine.analyze(request)

    assert all(

        request.start_date <= row.date

        <= request.end_date

        for row in result.history
    )


def test_cutoff(engine):

    request = make_request(
        as_of="2025-04-30"
    )

    result = engine.analyze(request)

    assert result.snapshot.date <= request.as_of


def test_short_history(engine):

    result = engine.analyze(

        make_request(

            start_date="2024-01-01",

            end_date="2024-01-05",
        )
    )

    assert result.status.value == "partial"

    assert result.snapshot.sma_200 is None


def test_missing_company(engine):

    result = engine.analyze(
        make_request(ticker="AMD")
    )

    assert result.status.value == "unavailable"


def test_finite_indicators(engine):

    result = engine.analyze(
        make_request()
    )

    for name in INDICATOR_FIELDS:

        value = getattr(
            result.snapshot,
            name,
        )

        if value is not None:

            assert np.isfinite(value)


def test_snapshot_matches_history(engine):

    result = engine.analyze(
        make_request(include_history=True)
    )

    assert result.snapshot == result.history[-1]


def test_future_observations_do_not_change_snapshot(
    engine,
):

    request = make_request()

    original = engine.analyze(request)

    data = engine.store.data.copy()

    future = data["date"] > pd.Timestamp(
        request.end_date
    )

    for column in [
        "open", "high", "low", "close", "adj_close"
    ]:

        data.loc[future, column] *= 100

    modified = TechnicalIndicatorEngine(
        HistoricalMarketStore(data)
    ).analyze(request)

    assert original.snapshot == modified.snapshot


def test_period_after_dataset(engine):

    result = engine.analyze(

        make_request(

            start_date="2026-01-01",

            end_date="2026-02-01",
        )
    )

    assert result.status.value == "unavailable"
