import pandas as pd
import pytest

from market.data_validation import (
    validate_market_dataframe,
)

from market.history_store import (
    HistoricalMarketStore,
)

from market.schemas import (
    MarketHistoryRequest,
)


@pytest.fixture
def market_data():

    return pd.DataFrame([

        {

            "ticker": "NVDA",

            "date": "2025-01-02",

            "open": 100.0,

            "high": 105.0,

            "low": 98.0,

            "close": 103.0,

            "adj_close": 103.0,

            "volume": 1000000,

            "ingested_at": "2026-11-04T12:00:00Z",
        },

        {

            "ticker": "NVDA",

            "date": "2025-01-03",

            "open": 103.0,

            "high": 108.0,

            "low": 102.0,

            "close": 107.0,

            "adj_close": 107.0,

            "volume": 1200000,

            "ingested_at": "2026-11-04T12:00:00Z",
        },
    ])


def make_request(**updates):

    payload = {

        "ticker": "NVDA",

        "start_date": "2025-01-02",

        "end_date": "2025-01-03",

        "as_of": "2026-11-04",
    }

    payload.update(updates)

    return MarketHistoryRequest(**payload)


def test_valid_market_data(market_data):

    valid, invalid, report = (
        validate_market_dataframe(market_data)
    )

    assert len(valid) == 2

    assert invalid.empty

    assert report["validation_rate"] == 1.0


@pytest.mark.parametrize(
    "column,value",
    [

        ("close", -10),

        ("open", 200),

        ("high", 50),

        ("low", 200),

        ("volume", -1),

        ("volume", 1.5),

        ("adj_close", -10),

        ("ticker", "UNKNOWN"),

        ("date", "invalid"),

        ("ingested_at", "invalid"),

        ("close", float("inf")),

        ("volume", float("inf")),
    ],
)
def test_invalid_market_data(
    market_data,
    column,
    value,
):

    market_data[column] = market_data[column].astype(object)
    market_data.loc[0, column] = value

    valid, invalid, report = (
        validate_market_dataframe(market_data)
    )

    assert len(valid) == 1

    assert len(invalid) == 1


def test_duplicate_observations(market_data):

    data = pd.concat([

        market_data,

        market_data.iloc[[0]],
    ])

    valid, invalid, _ = (
        validate_market_dataframe(data)
    )

    assert len(valid) == 1

    assert len(invalid) == 2


def test_missing_column(market_data):

    data = market_data.drop(
        columns=["close"]
    )

    with pytest.raises(ValueError):

        validate_market_dataframe(data)


def test_market_retrieval(market_data):

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(
        make_request()
    )

    assert result.status.value == "success"

    assert result.total_observations == 2


def test_cutoff_validation():

    with pytest.raises(ValueError):

        make_request(
            as_of="2025-01-02"
        )


def test_reversed_dates():

    with pytest.raises(ValueError):

        make_request(
            start_date="2025-01-04"
        )


def test_invalid_ticker():

    with pytest.raises(ValueError):

        make_request(
            ticker="UNKNOWN"
        )


def test_missing_company(market_data):

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(

        make_request(
            ticker="AMD"
        )
    )

    assert result.status.value == "unavailable"


def test_no_observations(market_data):

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(

        make_request(

            start_date="2024-01-01",

            end_date="2024-12-31",
        )
    )

    assert result.status.value == "unavailable"


def test_partial_coverage(market_data):

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(

        make_request(
            start_date="2025-01-01"
        )
    )

    assert result.status.value == "partial"


def test_missing_adjusted_price(market_data):

    market_data.loc[0, "adj_close"] = None

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(
        make_request()
    )

    assert result.status.value == "unavailable"


def test_close_price_available(market_data):

    market_data.loc[0, "adj_close"] = None

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(

        make_request(
            price_type="close"
        )
    )

    assert result.status.value == "success"


def test_future_observation_excluded(market_data):

    valid, _, _ = (
        validate_market_dataframe(market_data)
    )

    store = HistoricalMarketStore(valid)

    result = store.retrieve(

        make_request(

            end_date="2025-01-02",

            as_of="2025-01-02",
        )
    )

    assert result.total_observations == 1

    assert all(

        row.date <= result.request.as_of

        for row in result.observations
    )
