import numpy as np
import pandas as pd
import pytest

from market import comparison_calculations as cc


@pytest.fixture
def returns():

    return pd.DataFrame({

        "NVDA": [
            0.02, -0.01, 0.03, -0.02, 0.01
        ],

        "MSFT": [
            0.01, -0.005, 0.015, -0.01, 0.005
        ],
    })


def test_alignment():

    dates = pd.date_range(
        "2025-01-01",
        periods=4,
    )

    aligned, dropped = cc.align_prices({

        "NVDA": pd.Series(
            [100, 101, 102, 103],
            index=dates,
        ),

        "MSFT": pd.Series(
            [200, 202, 203],
            index=dates[[0, 2, 3]],
        ),
    })

    assert len(aligned) == 3

    assert dropped == {
        "NVDA": 1,
        "MSFT": 0,
    }


def test_duplicate_dates():

    dates = pd.to_datetime([
        "2025-01-01",
        "2025-01-01",
    ])

    with pytest.raises(ValueError):

        cc.align_prices({

            "NVDA": pd.Series(
                [100, 101],
                index=dates,
            ),

            "MSFT": pd.Series(
                [200, 201],
                index=dates,
            ),
        })


def test_correlation(returns):

    result = cc.correlation_matrix(
        returns
    )

    assert result.loc[
        "NVDA", "MSFT"
    ] == pytest.approx(1)


def test_covariance_symmetry(returns):

    result = cc.annualized_covariance(
        returns
    )

    np.testing.assert_allclose(
        result,
        result.T,
    )


def test_covariance_positive_semidefinite(returns):

    result = cc.annualized_covariance(
        returns
    )

    assert np.linalg.eigvalsh(
        result
    ).min() >= -1e-10


def test_beta(returns):

    result = cc.calculate_beta(
        returns["NVDA"],
        returns["MSFT"],
    )

    assert result == pytest.approx(2)


def test_self_beta(returns):

    assert cc.calculate_beta(
        returns["NVDA"],
        returns["NVDA"],
    ) == pytest.approx(1)


def test_zero_variance_beta():

    assert cc.calculate_beta(
        [0.01, 0.02, 0.03],
        [0.01, 0.01, 0.01],
    ) is None


def test_tracking_error(returns):

    result = cc.tracking_error(
        returns["NVDA"],
        returns["NVDA"],
    )

    assert result == pytest.approx(0)


def test_information_ratio_undefined(returns):

    assert cc.information_ratio(
        returns["NVDA"],
        returns["NVDA"],
    ) is None


def test_relative_return():

    result = cc.relative_return(
        [100, 120],
        [100, 110],
    )

    assert result == pytest.approx(
        1.2 / 1.1 - 1
    )


def test_equal_weight_returns(returns):

    result = cc.portfolio_returns(

        returns,

        {
            "NVDA": 0.5,
            "MSFT": 0.5,
        },
    )

    np.testing.assert_allclose(
        result,
        returns.mean(axis=1),
    )


def test_custom_weights(returns):

    result = cc.portfolio_returns(

        returns,

        {
            "NVDA": 0.8,
            "MSFT": 0.2,
        },
    )

    expected = (
        0.8 * returns["NVDA"]
        + 0.2 * returns["MSFT"]
    )

    np.testing.assert_allclose(
        result,
        expected,
    )


def test_invalid_weights(returns):

    with pytest.raises(ValueError):

        cc.portfolio_returns(

            returns,

            {
                "NVDA": 0.8,
                "MSFT": 0.8,
            },
        )


def test_portfolio_wealth():

    result = cc.portfolio_wealth(
        [0.10, -0.10]
    )

    np.testing.assert_allclose(
        result,
        [1, 1.1, 0.99],
    )


def test_risk_contribution_sum(returns):

    result = cc.risk_attribution(

        returns,

        {
            "NVDA": 0.5,
            "MSFT": 0.5,
        },
    )

    assert sum(
        result[
            "percentage_risk_contributions"
        ].values()
    ) == pytest.approx(1)


def test_perfect_correlation_diversification(returns):

    result = cc.risk_attribution(

        returns,

        {
            "NVDA": 0.5,
            "MSFT": 0.5,
        },
    )

    assert result[
        "diversification_ratio"
    ] == pytest.approx(1)


def test_diversification_benefit():

    returns = pd.DataFrame({

        "NVDA": [
            0.02, -0.01, 0.03, -0.02
        ],

        "MSFT": [
            -0.01, 0.02, -0.02, 0.01
        ],
    })

    result = cc.risk_attribution(

        returns,

        {
            "NVDA": 0.5,
            "MSFT": 0.5,
        },
    )

    assert result[
        "diversification_ratio"
    ] > 1


def test_constant_portfolio():

    returns = pd.DataFrame({

        "NVDA": [0.01] * 10,

        "MSFT": [0.01] * 10,
    })

    result = cc.risk_attribution(

        returns,

        {
            "NVDA": 0.5,
            "MSFT": 0.5,
        },
    )

    assert result[
        "diversification_ratio"
    ] is None
