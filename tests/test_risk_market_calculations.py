import numpy as np
import pytest

from risk.market_engine import MarketRiskEngine


def test_constant_prices():

    prices = np.full(150, 100.0)

    metrics = MarketRiskEngine.calculate_metrics(
        prices
    )

    assert metrics["annualized_volatility"] == 0

    assert metrics["drawdown_magnitude"] == 0

    assert metrics["historical_var"] == 0

    assert metrics["expected_shortfall"] == 0


def test_short_history():

    prices = np.linspace(100, 120, 10)

    metrics = MarketRiskEngine.calculate_metrics(
        prices
    )

    assert all(
        value is None
        for value in metrics.values()
    )


def test_tail_risk_minimum_history():

    prices = np.linspace(100, 120, 60)

    metrics = MarketRiskEngine.calculate_metrics(
        prices
    )

    assert metrics["annualized_volatility"] is not None

    assert metrics["historical_var"] is None

    assert metrics["expected_shortfall"] is None


def test_known_drawdown():

    prices = np.array(
        [100.0] * 20
        + [120.0, 90.0, 110.0]
    )

    metrics = MarketRiskEngine.calculate_metrics(
        prices
    )

    assert metrics["drawdown_magnitude"] == (
        pytest.approx(0.25)
    )


def test_known_tail_risk():

    returns = np.array(
        [-0.10, -0.08, -0.06, -0.04, -0.02]
        + [0.01] * 95
    )

    var, es = (
        MarketRiskEngine.calculate_tail_risk(
            returns
        )
    )

    assert var == pytest.approx(0.02)

    assert es == pytest.approx(0.06)


def test_fractional_tail():

    returns = np.array(
        [-0.10, -0.08, -0.06, -0.04, -0.02, -0.01]
        + [0.01] * 104
    )

    var, es = (
        MarketRiskEngine.calculate_tail_risk(
            returns
        )
    )

    assert var == pytest.approx(0.01)

    assert es == pytest.approx(
        (0.30 + 0.005) / 5.5
    )


@pytest.mark.parametrize(
    "seed",
    range(10),
)
def test_expected_shortfall_order(seed):

    rng = np.random.default_rng(seed)

    returns = rng.normal(
        0.001,
        0.02,
        size=253,
    )

    var, es = (
        MarketRiskEngine.calculate_tail_risk(
            returns
        )
    )

    assert es >= var - 1e-12


def test_insufficient_tail_observations():

    var, es = (
        MarketRiskEngine.calculate_tail_risk(
            np.zeros(99)
        )
    )

    assert var is None

    assert es is None
