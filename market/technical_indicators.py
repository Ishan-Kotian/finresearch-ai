import numpy as np
import pandas as pd

from market.settings import TRADING_DAYS_PER_YEAR


def validate_period(period):

    if not isinstance(period, int) or period < 1:

        raise ValueError(
            "Period must be a positive integer"
        )


def sma(prices, period):

    validate_period(period)

    return prices.rolling(
        window=period,
        min_periods=period,
    ).mean()


def ema(prices, period):

    validate_period(period)

    return prices.ewm(
        span=period,
        adjust=False,
        min_periods=period,
    ).mean()


def wilder_average(values, period):

    validate_period(period)

    values = pd.Series(
        values,
        dtype=float,
    )

    output = pd.Series(
        np.nan,
        index=values.index,
        dtype=float,
    )

    seed = []

    previous = None

    for i, value in enumerate(values):

        if not np.isfinite(value):

            seed = []

            previous = None

            continue

        if previous is None:

            seed.append(value)

            if len(seed) == period:

                previous = float(np.mean(seed))

                output.iloc[i] = previous

        else:

            previous = (
                previous * (period - 1) + value
            ) / period

            output.iloc[i] = previous

    return output


def rsi(prices, period=14):

    delta = prices.diff()

    gains = delta.clip(lower=0)

    losses = -delta.clip(upper=0)

    avg_gain = wilder_average(
        gains,
        period,
    )

    avg_loss = wilder_average(
        losses,
        period,
    )

    ratio = avg_gain / avg_loss.replace(
        0,
        np.nan,
    )

    result = 100 - (
        100 / (1 + ratio)
    )

    result = result.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100.0,
    )

    result = result.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0.0,
    )

    result = result.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50.0,
    )

    return result


def macd(
    prices,
    fast=12,
    slow=26,
    signal=9,
):

    if fast >= slow:

        raise ValueError(
            "Fast period must be shorter than slow"
        )

    line = ema(
        prices,
        fast,
    ) - ema(
        prices,
        slow,
    )

    signal_line = ema(
        line,
        signal,
    )

    histogram = line - signal_line

    return line, signal_line, histogram


def bollinger_bands(
    prices,
    period=20,
    deviations=2.0,
):

    validate_period(period)

    if not np.isfinite(deviations) or deviations <= 0:

        raise ValueError(
            "Band deviations must be positive"
        )

    middle = sma(
        prices,
        period,
    )

    std = prices.rolling(
        period,
        min_periods=period,
    ).std(ddof=0)

    upper = middle + deviations * std

    lower = middle - deviations * std

    return upper, middle, lower


def true_range(high, low, close):

    previous_close = close.shift(1)

    components = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    )

    return components.max(axis=1)


def atr(
    high,
    low,
    close,
    period=14,
):

    ranges = true_range(
        high,
        low,
        close,
    )

    return wilder_average(
        ranges,
        period,
    )


def obv(prices, volume):

    direction = np.sign(
        prices.diff()
    ).fillna(0)

    return (
        direction * volume
    ).cumsum()


def rate_of_change(prices, period):

    validate_period(period)

    return prices.pct_change(
        periods=period,
        fill_method=None,
    )


def rolling_volatility(prices, period):

    validate_period(period)

    returns = prices.pct_change(
        fill_method=None
    )

    return returns.rolling(
        period,
        min_periods=period,
    ).std(ddof=1) * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )


def rolling_drawdown(prices, period):

    validate_period(period)

    peak = prices.rolling(
        period,
        min_periods=period,
    ).max()

    return prices / peak - 1


def calculate_indicators(
    frame,
    price_column="adj_close",
):

    if price_column not in {
        "close",
        "adj_close",
    }:

        raise ValueError(
            "Unsupported price column"
        )

    data = frame.copy()

    prices = data[price_column].astype(float)

    if (
        not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):

        raise ValueError(
            "Invalid price series"
        )

    data["price"] = prices

    for period in [20, 50, 200]:

        data[f"sma_{period}"] = sma(
            prices,
            period,
        )

    for period in [12, 26]:

        data[f"ema_{period}"] = ema(
            prices,
            period,
        )

    data["rsi_14"] = rsi(prices)

    (
        data["macd"],
        data["macd_signal"],
        data["macd_histogram"],
    ) = macd(prices)

    (
        data["bollinger_upper"],
        data["bollinger_middle"],
        data["bollinger_lower"],
    ) = bollinger_bands(prices)

    # ATR requires consistent OHLC price units.
    # Keep it on the original OHLC series.

    data["atr_14"] = atr(
        data["high"],
        data["low"],
        data["close"],
    )

    data["obv"] = obv(
        prices,
        data["volume"],
    )

    for period in [10, 20]:

        data[f"roc_{period}"] = (
            rate_of_change(prices, period)
        )

    for period in [20, 60]:

        data[f"rolling_volatility_{period}"] = (
            rolling_volatility(prices, period)
        )

    data["rolling_drawdown_252"] = (
        rolling_drawdown(prices, 252)
    )

    return data
