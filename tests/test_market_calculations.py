from datetime import date

import numpy as np
import pytest

from market import calculations as calc


def test_daily_returns():

    result = calc.daily_returns(
        [100, 110, 121]
    )

    assert result == pytest.approx(
        [0.10, 0.10]
    )


def test_cumulative_return():

    assert calc.cumulative_return(
        [100, 110, 121]
    ) == pytest.approx(0.21)


def test_negative_return():

    assert calc.cumulative_return(
        [100, 80]
    ) == pytest.approx(-0.20)


def test_flat_return():

    assert calc.cumulative_return(
        [100, 100]
    ) == 0


@pytest.mark.parametrize(
    "prices",
    [
        [],
        [100],
        [100, 0],
        [100, -10],
        [100, float("nan")],
        [100, float("inf")],
        [[100, 110]],
    ],
)
def test_invalid_prices(prices):

    with pytest.raises(ValueError):

        calc.daily_returns(prices)


def test_annualized_return():

    prices = 100 * (
        1.001 ** np.arange(253)
    )

    assert calc.annualized_return(
        prices
    ) == pytest.approx(
        1.001 ** 252 - 1
    )


def test_cagr():

    result = calc.calculate_cagr(

        [100, 121],

        date(2020, 1, 1),

        date(2022, 1, 1),
    )

    assert result == pytest.approx(
        0.10,
        abs=0.001,
    )


def test_cagr_same_date():

    assert calc.calculate_cagr(

        [100, 110],

        date(2025, 1, 1),

        date(2025, 1, 1),

    ) is None


def test_volatility():

    returns = [0.01, -0.01, 0.02]

    expected = (
        np.std(returns, ddof=1)
        * np.sqrt(252)
    )

    assert calc.annualized_volatility(
        returns
    ) == pytest.approx(expected)


def test_insufficient_volatility():

    assert calc.annualized_volatility(
        [0.01]
    ) is None


def test_sharpe():

    returns = [0.01, -0.01, 0.02]

    expected = (

        np.mean(returns)

        / np.std(returns, ddof=1)

        * np.sqrt(252)
    )

    assert calc.sharpe_ratio(
        returns
    ) == pytest.approx(expected)


def test_zero_volatility_sharpe():

    assert calc.sharpe_ratio(
        [0.01, 0.01, 0.01]
    ) is None


def test_daily_risk_free_rate():

    daily = calc.daily_risk_free_rate(
        0.05
    )

    assert (
        (1 + daily) ** 252 - 1
    ) == pytest.approx(0.05)


def test_downside_deviation():

    returns = [0.01, -0.02, 0.03]

    expected = (
        np.sqrt(0.02 ** 2 / 3)
        * np.sqrt(252)
    )

    assert calc.downside_deviation(
        returns
    ) == pytest.approx(expected)


def test_sortino_no_downside():

    assert calc.sortino_ratio(
        [0.01, 0.02, 0.03]
    ) is None


def test_drawdown_series():

    result = calc.drawdown_series(
        [100, 120, 90, 110, 130]
    )

    assert result == pytest.approx(
        [0, 0, -0.25, -1/12, 0]
    )


def test_maximum_drawdown():

    assert calc.maximum_drawdown(
        [100, 120, 90, 110, 130]
    ) == pytest.approx(-0.25)


def test_current_drawdown():

    assert calc.current_drawdown(
        [100, 120, 90]
    ) == pytest.approx(-0.25)


def test_calmar():

    assert calc.calmar_ratio(
        0.20,
        -0.10,
    ) == pytest.approx(2.0)


def test_calmar_zero_drawdown():

    assert calc.calmar_ratio(
        0.20,
        0,
    ) is None


def test_insufficient_tail_observations():

    assert calc.historical_tail_risk(
        [0.01, -0.02],
        0.95,
    ) == (None, None)


def test_historical_tail_risk():

    returns = np.linspace(
        -0.10,
        0.10,
        200,
    )

    var, es = calc.historical_tail_risk(
        returns,
        0.95,
    )

    assert var > 0

    assert es >= var


def test_tail_risk_known_distribution():

    returns = (
        [-0.10] * 5
        + [0.01] * 95
    )

    var, es = calc.historical_tail_risk(
        returns,
        0.95,
    )

    assert var == pytest.approx(0.10)

    assert es == pytest.approx(0.10)


def test_invalid_confidence():

    with pytest.raises(ValueError):

        calc.historical_tail_risk(
            [0.01, -0.02],
            1.0,
        )


def test_distribution_statistics():

    result = calc.distribution_statistics(
        [-0.02, -0.01, 0, 0.01, 0.02]
    )

    assert result["skewness"] == (
        pytest.approx(0)
    )


def test_insufficient_distribution_statistics():

    result = calc.distribution_statistics(
        [0.01]
    )

    assert result["skewness"] is None

    assert result["excess_kurtosis"] is None
