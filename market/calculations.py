import math

import numpy as np
import pandas as pd

from market.settings import (
    TRADING_DAYS_PER_YEAR,
)


def validate_prices(prices):

    values = np.asarray(
        prices,
        dtype=np.float64,
    )

    if values.ndim != 1:

        raise ValueError(
            "Prices must be one-dimensional"
        )

    if len(values) < 2:

        raise ValueError(
            "At least two prices are required"
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Prices contain nonfinite values"
        )

    if np.any(values <= 0):

        raise ValueError(
            "Prices must be positive"
        )

    return values


def daily_returns(prices):

    values = validate_prices(prices)

    return values[1:] / values[:-1] - 1


def cumulative_return(prices):

    values = validate_prices(prices)

    return float(
        values[-1] / values[0] - 1
    )


def annualized_return(prices):

    values = validate_prices(prices)

    periods = len(values) - 1

    return float(

        (values[-1] / values[0])
        ** (TRADING_DAYS_PER_YEAR / periods)

        - 1
    )


def calculate_cagr(prices, start_date, end_date):

    values = validate_prices(prices)

    days = (
        end_date - start_date
    ).days

    if days <= 0:

        return None

    years = days / 365.25

    return float(

        (values[-1] / values[0])
        ** (1 / years)

        - 1
    )


def annualized_volatility(returns):

    values = np.asarray(
        returns,
        dtype=float,
    )

    if len(values) < 2:

        return None

    return float(

        np.std(values, ddof=1)

        * math.sqrt(TRADING_DAYS_PER_YEAR)
    )


def daily_risk_free_rate(annual_rate):

    if not math.isfinite(annual_rate):

        raise ValueError(
            "Risk-free rate must be finite"
        )

    if annual_rate <= -1:

        raise ValueError(
            "Invalid risk-free rate"
        )

    return (

        (1 + annual_rate)
        ** (1 / TRADING_DAYS_PER_YEAR)

        - 1
    )


def sharpe_ratio(
    returns,
    risk_free_rate=0.0,
):

    values = np.asarray(
        returns,
        dtype=float,
    )

    if len(values) < 2:

        return None

    volatility = np.std(
        values,
        ddof=1,
    )

    if volatility <= 1e-12:

        return None

    excess = (

        values

        - daily_risk_free_rate(
            risk_free_rate
        )
    )

    return float(

        np.mean(excess)

        / volatility

        * math.sqrt(TRADING_DAYS_PER_YEAR)
    )


def downside_deviation(
    returns,
    risk_free_rate=0.0,
):

    values = np.asarray(
        returns,
        dtype=float,
    )

    if len(values) < 2:

        return None

    excess = (

        values

        - daily_risk_free_rate(
            risk_free_rate
        )
    )

    downside = np.minimum(
        excess,
        0,
    )

    return float(

        np.sqrt(
            np.mean(downside ** 2)
        )

        * math.sqrt(TRADING_DAYS_PER_YEAR)
    )


def sortino_ratio(
    returns,
    risk_free_rate=0.0,
):

    values = np.asarray(
        returns,
        dtype=float,
    )

    downside = downside_deviation(
        values,
        risk_free_rate,
    )

    if downside is None or downside <= 1e-12:

        return None

    excess = (

        values

        - daily_risk_free_rate(
            risk_free_rate
        )
    )

    return float(

        np.mean(excess)

        * TRADING_DAYS_PER_YEAR

        / downside
    )


def drawdown_series(prices):

    values = validate_prices(prices)

    peaks = np.maximum.accumulate(
        values
    )

    return values / peaks - 1


def maximum_drawdown(prices):

    return float(
        np.min(drawdown_series(prices))
    )


def current_drawdown(prices):

    return float(
        drawdown_series(prices)[-1]
    )


def calmar_ratio(cagr, drawdown):

    if cagr is None:

        return None

    if abs(drawdown) <= 1e-12:

        return None

    return float(
        cagr / abs(drawdown)
    )


def historical_tail_risk(
    returns,
    confidence_level=0.95,
):

    values = np.asarray(
        returns,
        dtype=float,
    )

    if not 0 < confidence_level < 1:

        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    if not np.isfinite(values).all():

        raise ValueError(
            "Returns must be finite"
        )

    # Require at least five expected tail observations.

    tail_size = (
        len(values)
        * (1 - confidence_level)
    )

    if tail_size < 5 - 1e-9:

        return None, None

    losses = np.sort(-values)[::-1]

    # Empirical quantile with an explicit convention.

    var = float(

        np.quantile(
            losses,
            confidence_level,
            method="higher",
        )
    )

    # Fractionally weighted empirical tail mean.

    whole = int(
        math.floor(tail_size + 1e-10)
    )

    fraction = max(
        0.0,
        tail_size - whole,
    )

    total = float(
        losses[:whole].sum()
    )

    if fraction > 0 and whole < len(losses):

        total += (
            fraction * losses[whole]
        )

    expected_shortfall = (
        total / tail_size
    )

    return var, float(expected_shortfall)


def distribution_statistics(returns):

    values = pd.Series(
        returns,
        dtype=float,
    )

    skew = (
        values.skew()
        if len(values) >= 3
        else None
    )

    kurtosis = (
        values.kurt()
        if len(values) >= 4
        else None
    )

    def finite_or_none(value):

        if value is None:

            return None

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    return {

        "skewness": finite_or_none(skew),

        "excess_kurtosis": (
            finite_or_none(kurtosis)
        ),
    }
