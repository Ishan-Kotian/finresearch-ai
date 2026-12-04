import numpy as np
import pandas as pd

from market.settings import TRADING_DAYS_PER_YEAR

from market import calculations as calc


def align_prices(series_by_ticker):

    if len(series_by_ticker) < 2:
        raise ValueError(
            "At least two companies required"
        )

    for ticker, series in series_by_ticker.items():

        if series.index.has_duplicates:
            raise ValueError(
                f"Duplicate dates: {ticker}"
            )

        if not np.isfinite(series).all():
            raise ValueError(
                f"Nonfinite prices: {ticker}"
            )

        if (series <= 0).any():
            raise ValueError(
                f"Nonpositive prices: {ticker}"
            )

    aligned = pd.concat(
        series_by_ticker,
        axis=1,
        join="inner",
    ).sort_index()

    dropped = {
        ticker: len(series) - len(aligned)
        for ticker, series
        in series_by_ticker.items()
    }

    return aligned, dropped


def aligned_returns(prices):

    if len(prices) < 3:
        raise ValueError(
            "At least three common prices required"
        )

    returns = prices.pct_change(
        fill_method=None
    ).iloc[1:]

    if not np.isfinite(
        returns.to_numpy()
    ).all():

        raise ValueError("Invalid aligned returns")

    return returns


def correlation_matrix(returns):

    return returns.corr(method="pearson")


def annualized_covariance(returns):

    return (
        returns.cov()
        * TRADING_DAYS_PER_YEAR
    )


def calculate_beta(asset, benchmark):

    asset = np.asarray(asset, dtype=float)

    benchmark = np.asarray(
        benchmark,
        dtype=float,
    )

    if len(asset) != len(benchmark):
        raise ValueError("Unaligned return series")

    if len(asset) < 2:
        return None

    variance = np.var(
        benchmark,
        ddof=1,
    )

    if variance <= 1e-12:
        return None

    covariance = np.cov(
        asset,
        benchmark,
        ddof=1,
    )[0, 1]

    return float(covariance / variance)


def tracking_error(asset, benchmark):

    asset = np.asarray(asset, dtype=float)

    benchmark = np.asarray(
        benchmark,
        dtype=float,
    )

    if len(asset) != len(benchmark):
        raise ValueError("Unaligned return series")

    return calc.annualized_volatility(
        asset - benchmark
    )


def information_ratio(asset, benchmark):

    error = tracking_error(
        asset,
        benchmark,
    )

    if error is None or error <= 1e-12:
        return None

    active = (
        np.asarray(asset)
        - np.asarray(benchmark)
    )

    return float(
        active.mean()
        * TRADING_DAYS_PER_YEAR
        / error
    )


def relative_return(asset_prices, benchmark_prices):

    asset = calc.cumulative_return(
        asset_prices
    )

    benchmark = calc.cumulative_return(
        benchmark_prices
    )

    return float(
        (1 + asset) / (1 + benchmark) - 1
    )


def portfolio_returns(returns, weights):

    if set(weights) != set(returns.columns):
        raise ValueError("Portfolio scope mismatch")

    vector = np.asarray(
        [
            weights[ticker]
            for ticker in returns.columns
        ],
        dtype=float,
    )

    if (
        not np.isfinite(vector).all()
        or (vector < 0).any()
        or not np.isclose(
            vector.sum(),
            1.0,
            atol=1e-8,
            rtol=0,
        )
    ):
        raise ValueError("Invalid portfolio weights")

    return pd.Series(
        returns.to_numpy() @ vector,
        index=returns.index,
        name="portfolio_return",
    )


def portfolio_wealth(returns):

    values = np.asarray(
        returns,
        dtype=float,
    )

    if (
        not np.isfinite(values).all()
        or (values <= -1).any()
    ):
        raise ValueError("Invalid portfolio returns")

    return np.concatenate(
        [
            [1.0],
            np.cumprod(1 + values),
        ]
    )


def risk_attribution(returns, weights):

    portfolio_returns(returns, weights)

    columns = list(returns.columns)

    vector = np.asarray([
        weights[ticker]
        for ticker in columns
    ])

    covariance = annualized_covariance(
        returns
    ).to_numpy()

    variance = float(
        vector @ covariance @ vector
    )

    volatility = np.sqrt(
        max(variance, 0.0)
    )

    if volatility <= 1e-12:

        return {
            "diversification_ratio": None,
            "risk_contributions": {},
            "percentage_risk_contributions": {},
        }

    individual_volatility = np.sqrt(
        np.maximum(
            np.diag(covariance),
            0,
        )
    )

    contributions = (
        vector * (covariance @ vector)
        / volatility
    )

    percentage = contributions / volatility

    return {

        "diversification_ratio": float(
            vector @ individual_volatility
            / volatility
        ),

        "risk_contributions": dict(
            zip(
                columns,
                contributions.tolist(),
            )
        ),

        "percentage_risk_contributions": dict(
            zip(
                columns,
                percentage.tolist(),
            )
        ),
    }
