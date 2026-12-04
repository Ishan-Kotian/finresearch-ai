import numpy as np
import pandas as pd
import pytest

from market import technical_indicators as ti


def test_sma():

    prices = pd.Series([10, 20, 30, 40])

    result = ti.sma(prices, 3)

    assert pd.isna(result.iloc[1])

    assert result.iloc[2] == 20

    assert result.iloc[3] == 30


def test_ema_constant():

    prices = pd.Series([100.0] * 30)

    result = ti.ema(prices, 12)

    assert result.iloc[-1] == 100


def test_ema_warmup():

    prices = pd.Series(range(20))

    result = ti.ema(prices, 12)

    assert result.iloc[:11].isna().all()

    assert pd.notna(result.iloc[11])


def test_wilder_seed():

    result = ti.wilder_average(
        pd.Series([1, 2, 3, 4]),
        3,
    )

    assert result.iloc[2] == 2

    assert result.iloc[3] == pytest.approx(
        8 / 3
    )


def test_rsi_rising_prices():

    prices = pd.Series(
        np.arange(100, 150)
    )

    assert ti.rsi(prices).iloc[-1] == 100


def test_rsi_falling_prices():

    prices = pd.Series(
        np.arange(150, 100, -1)
    )

    assert ti.rsi(prices).iloc[-1] == 0


def test_rsi_flat_prices():

    prices = pd.Series([100.0] * 50)

    assert ti.rsi(prices).iloc[-1] == 50


def test_rsi_bounds():

    prices = pd.Series(
        100 + np.sin(np.arange(100)) * 10
    )

    values = ti.rsi(prices).dropna()

    assert values.between(0, 100).all()


def test_rsi_warmup():

    prices = pd.Series(range(100, 150))

    result = ti.rsi(prices)

    assert result.iloc[:14].isna().all()

    assert pd.notna(result.iloc[14])


def test_macd_flat_prices():

    prices = pd.Series([100.0] * 60)

    line, signal, histogram = ti.macd(prices)

    assert line.iloc[-1] == 0

    assert signal.iloc[-1] == 0

    assert histogram.iloc[-1] == 0


def test_macd_identity():

    prices = pd.Series(
        100 + np.arange(100)
    )

    line, signal, histogram = ti.macd(prices)

    assert histogram.iloc[-1] == pytest.approx(
        line.iloc[-1] - signal.iloc[-1]
    )


def test_macd_invalid_periods():

    with pytest.raises(ValueError):

        ti.macd(
            pd.Series(range(100)),
            fast=26,
            slow=12,
        )


def test_bollinger_ordering():

    prices = pd.Series(
        np.arange(100, 150)
    )

    upper, middle, lower = (
        ti.bollinger_bands(prices)
    )

    assert upper.iloc[-1] >= middle.iloc[-1]

    assert middle.iloc[-1] >= lower.iloc[-1]


def test_bollinger_flat():

    prices = pd.Series([100.0] * 30)

    upper, middle, lower = (
        ti.bollinger_bands(prices)
    )

    assert upper.iloc[-1] == 100

    assert middle.iloc[-1] == 100

    assert lower.iloc[-1] == 100


def test_true_range_gap():

    high = pd.Series([105, 125])

    low = pd.Series([95, 120])

    close = pd.Series([100, 123])

    result = ti.true_range(
        high,
        low,
        close,
    )

    assert result.iloc[1] == 25


def test_atr_constant_range():

    high = pd.Series([105.0] * 30)

    low = pd.Series([95.0] * 30)

    close = pd.Series([100.0] * 30)

    assert ti.atr(
        high,
        low,
        close,
    ).iloc[-1] == 10


def test_obv():

    prices = pd.Series([100, 110, 105, 105])

    volume = pd.Series([10, 20, 30, 40])

    result = ti.obv(prices, volume)

    assert result.tolist() == [
        0, 20, -10, -10
    ]


def test_roc():

    prices = pd.Series([100, 110, 121])

    assert ti.rate_of_change(
        prices,
        2,
    ).iloc[-1] == pytest.approx(0.21)


def test_rolling_volatility():

    prices = pd.Series(
        100 * 1.01 ** np.arange(50)
    )

    result = ti.rolling_volatility(
        prices,
        20,
    )

    assert result.iloc[-1] == pytest.approx(
        0,
        abs=1e-10,
    )


def test_rolling_drawdown():

    prices = pd.Series([100, 120, 90])

    result = ti.rolling_drawdown(
        prices,
        3,
    )

    assert result.iloc[-1] == pytest.approx(
        -0.25
    )


@pytest.mark.parametrize("period", [0, -1, 1.5])
def test_invalid_period(period):

    with pytest.raises(ValueError):

        ti.sma(
            pd.Series([100, 110]),
            period,
        )


def test_no_future_leakage():

    prices = pd.Series(
        100 + np.sin(np.arange(100)) * 10
    )

    extended = pd.concat(

        [
            prices,
            pd.Series([10000, 20000]),
        ],

        ignore_index=True,
    )

    functions = [

        lambda p: ti.sma(p, 20),

        lambda p: ti.ema(p, 12),

        lambda p: ti.rsi(p),

        lambda p: ti.macd(p)[0],

        lambda p: ti.macd(p)[1],

        lambda p: ti.bollinger_bands(p)[0],

        lambda p: ti.rolling_volatility(p, 20),

        lambda p: ti.rolling_drawdown(p, 20),
    ]

    for function in functions:

        original = function(prices)

        expanded = function(extended).iloc[:100]

        np.testing.assert_allclose(

            original.to_numpy(),

            expanded.to_numpy(),

            equal_nan=True,
        )
