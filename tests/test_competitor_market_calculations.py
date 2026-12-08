import numpy as np
import pytest

from competitor.market_calculations import (
    prices_to_returns,
    validate_returns,
    wealth_index,
    maximum_drawdown,
    equal_weight_returns,
    performance,
    relative_performance,
    rolling_relative,
    rank_companies,
)

from competitor.market_schemas import PeerPerformance


def test_price_returns():

    result = prices_to_returns(
        [100, 110, 121]
    )

    np.testing.assert_allclose(
        result,
        [0.1, 0.1],
    )


@pytest.mark.parametrize(
    "prices",
    [
        [],
        [100],
        [100, 0],
        [100, -10],
        [100, np.nan],
        [100, np.inf],
    ],
)
def test_invalid_prices(prices):

    with pytest.raises(ValueError):

        prices_to_returns(prices)


@pytest.mark.parametrize(
    "returns",
    [
        [],
        [-1],
        [-1.5],
        [np.nan],
        [np.inf],
    ],
)
def test_invalid_returns(returns):

    with pytest.raises(ValueError):

        validate_returns(returns)


def test_wealth_index():

    result = wealth_index(
        [0.1, 0.1]
    )

    np.testing.assert_allclose(
        result,
        [1, 1.1, 1.21],
    )


def test_maximum_drawdown():

    wealth = np.array([
        1,
        1.5,
        1.2,
        1.4,
    ])

    assert maximum_drawdown(
        wealth
    ) == pytest.approx(-0.2)


def test_equal_weight_returns():

    matrix = np.array([
        [0.1, 0.2],
        [-0.1, 0.1],
    ])

    result = equal_weight_returns(matrix)

    np.testing.assert_allclose(
        result,
        [0.15, 0],
        atol=1e-12,
    )


def test_single_peer():

    matrix = np.array([
        [0.1],
        [-0.05],
    ])

    result = equal_weight_returns(matrix)

    np.testing.assert_allclose(
        result,
        [0.1, -0.05],
    )


def test_short_period():

    result = performance(
        "NVDA",
        [0.1, 0.1],
    )

    assert result.cumulative_return == pytest.approx(
        0.21
    )

    assert result.annualized_volatility is None

    assert result.sharpe_ratio is None


def test_annualized_volatility():

    returns = np.array([
        0.01,
        -0.01,
    ] * 20)

    result = performance(
        "NVDA",
        returns,
    )

    expected = (
        np.std(returns, ddof=1)
        * np.sqrt(252)
    )

    assert result.annualized_volatility == pytest.approx(
        expected
    )


def test_zero_variance():

    result = performance(
        "NVDA",
        np.zeros(30),
    )

    assert result.sharpe_ratio is None

    assert result.annualized_volatility == 0


def test_relative_return():

    result = relative_performance(
        [0.5],
        [0.25],
    )

    assert result.relative_return == pytest.approx(
        0.2
    )

    assert result.active_return == pytest.approx(
        0.25
    )


def test_identical_series():

    returns = np.array([
        0.01,
        -0.02,
        0.03,
    ] * 25)

    result = relative_performance(
        returns,
        returns,
    )

    assert result.relative_return == pytest.approx(0)

    assert result.beta == pytest.approx(1)

    assert result.correlation == pytest.approx(1)

    assert result.tracking_error == pytest.approx(0)

    assert result.information_ratio is None


def test_beta():

    peer = np.array([
        0.01,
        -0.02,
        0.03,
    ] * 20)

    target = peer * 2

    result = relative_performance(
        target,
        peer,
    )

    assert result.beta == pytest.approx(2)


def test_rolling_relative():

    target = wealth_index(
        np.full(60, 0.01)
    )

    peer = wealth_index(
        np.zeros(60)
    )

    result = rolling_relative(
        target,
        peer,
        20,
    )

    assert result[19] is None

    assert result[20] == pytest.approx(
        1.01 ** 20 - 1
    )


def test_rankings():

    companies = [
        PeerPerformance(
            ticker="NVDA",
            cumulative_return=0.5,
            annualized_volatility=0.4,
            sharpe_ratio=1.2,
            maximum_drawdown=-0.2,
        ),

        PeerPerformance(
            ticker="AMD",
            cumulative_return=0.3,
            annualized_volatility=0.5,
            sharpe_ratio=0.8,
            maximum_drawdown=-0.3,
        ),
    ]

    result = rank_companies(companies)

    for ranks in result.values():

        assert ranks["NVDA"] == 1

        assert ranks["AMD"] == 2


def test_missing_risk_metric_withholds_ranking():

    companies = [
        performance("NVDA", [0.1]),
        performance("AMD", [0.2]),
    ]

    result = rank_companies(companies)

    assert "sharpe_ratio" not in result

    assert "annualized_volatility" not in result

    assert result["cumulative_return"]["AMD"] == 1
