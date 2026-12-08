import numpy as np

from competitor.market_schemas import (
    PeerPerformance,
    RelativePerformance,
)


TRADING_DAYS = 252

MIN_RISK_OBSERVATIONS = 20

EPSILON = 1e-12


def validate_returns(returns):

    values = np.asarray(
        returns,
        dtype=np.float64,
    )

    if values.ndim != 1 or len(values) == 0:

        raise ValueError("Invalid return series")

    if not np.isfinite(values).all():

        raise ValueError("Nonfinite returns")

    if np.any(values <= -1):

        raise ValueError("Invalid simple returns")

    return values


def prices_to_returns(prices):

    prices = np.asarray(
        prices,
        dtype=np.float64,
    )

    if prices.ndim != 1 or len(prices) < 2:

        raise ValueError("Insufficient prices")

    if (
        not np.isfinite(prices).all()
        or np.any(prices <= 0)
    ):

        raise ValueError("Invalid market prices")

    return validate_returns(
        prices[1:] / prices[:-1] - 1
    )


def wealth_index(returns):

    returns = validate_returns(returns)

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):

        wealth = np.concatenate([
            [1.0],
            np.cumprod(1 + returns),
        ])

    if (
        not np.isfinite(wealth).all()
        or np.any(wealth <= 0)
    ):

        raise ValueError("Invalid compounded wealth")

    return wealth


def maximum_drawdown(wealth):

    peaks = np.maximum.accumulate(wealth)

    return float(
        np.min(wealth / peaks - 1)
    )


def equal_weight_returns(return_matrix):

    matrix = np.asarray(
        return_matrix,
        dtype=np.float64,
    )

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
    ):

        raise ValueError("Invalid peer return matrix")

    if (
        not np.isfinite(matrix).all()
        or np.any(matrix <= -1)
    ):

        raise ValueError("Invalid peer returns")

    return validate_returns(
        matrix.mean(axis=1)
    )


def performance(
    ticker,
    returns,
    risk_free_rate=0,
):

    returns = validate_returns(returns)

    wealth = wealth_index(returns)

    volatility = None

    sharpe = None

    if len(returns) >= MIN_RISK_OBSERVATIONS:

        daily_std = float(
            np.std(returns, ddof=1)
        )

        volatility = (
            daily_std * np.sqrt(TRADING_DAYS)
        )

        daily_rf = (
            (1 + risk_free_rate)
            ** (1 / TRADING_DAYS)
            - 1
        )

        if daily_std > EPSILON:

            sharpe = float(
                np.mean(returns - daily_rf)
                / daily_std
                * np.sqrt(TRADING_DAYS)
            )

    return PeerPerformance(
        ticker=ticker,
        cumulative_return=float(wealth[-1] - 1),
        annualized_volatility=volatility,
        sharpe_ratio=sharpe,
        maximum_drawdown=maximum_drawdown(wealth),
    )


def rolling_relative(
    target_wealth,
    peer_wealth,
    window,
):

    if window < 1:

        raise ValueError("Invalid rolling window")

    if len(target_wealth) != len(peer_wealth):

        raise ValueError("Wealth alignment mismatch")

    values = [None] * len(target_wealth)

    for index in range(
        window,
        len(target_wealth),
    ):

        target_growth = (
            target_wealth[index]
            / target_wealth[index - window]
        )

        peer_growth = (
            peer_wealth[index]
            / peer_wealth[index - window]
        )

        values[index] = float(
            target_growth / peer_growth - 1
        )

    return values


def relative_performance(
    target_returns,
    peer_returns,
):

    target = validate_returns(target_returns)

    peer = validate_returns(peer_returns)

    if len(target) != len(peer):

        raise ValueError("Return alignment mismatch")

    target_wealth = wealth_index(target)

    peer_wealth = wealth_index(peer)

    active = target - peer

    beta = None

    correlation = None

    tracking_error = None

    information_ratio = None

    if len(target) >= MIN_RISK_OBSERVATIONS:

        peer_variance = float(
            np.var(peer, ddof=1)
        )

        peer_std = float(
            np.std(peer, ddof=1)
        )

        target_std = float(
            np.std(target, ddof=1)
        )

        active_std = float(
            np.std(active, ddof=1)
        )

        if peer_std > EPSILON:

            beta = float(
                np.cov(target, peer, ddof=1)[0, 1]
                / peer_variance
            )

        if (
            target_std > EPSILON
            and peer_std > EPSILON
        ):

            correlation = float(
                np.clip(
                    np.corrcoef(target, peer)[0, 1],
                    -1,
                    1,
                )
            )

        tracking_error = float(
            active_std * np.sqrt(TRADING_DAYS)
        )

        if tracking_error > EPSILON:

            information_ratio = float(
                np.mean(active)
                * TRADING_DAYS
                / tracking_error
            )

    rolling_20 = rolling_relative(
        target_wealth,
        peer_wealth,
        20,
    )

    rolling_60 = rolling_relative(
        target_wealth,
        peer_wealth,
        60,
    )

    return RelativePerformance(
        relative_return=float(
            target_wealth[-1]
            / peer_wealth[-1]
            - 1
        ),
        active_return=float(
            target_wealth[-1]
            - peer_wealth[-1]
        ),
        beta=beta,
        correlation=correlation,
        tracking_error=tracking_error,
        information_ratio=information_ratio,
        outperforming_day_ratio=float(
            np.mean(target > peer)
        ),
        rolling_relative_20=rolling_20[-1],
        rolling_relative_60=rolling_60[-1],
    )


def rank_companies(companies):

    directions = {
        "cumulative_return": True,
        "annualized_volatility": False,
        "sharpe_ratio": True,
        "maximum_drawdown": True,
    }

    rankings = {}

    for metric, descending in directions.items():

        values = {
            item.ticker: getattr(item, metric)
            for item in companies
        }

        if any(
            value is None
            for value in values.values()
        ):

            continue

        ordered = sorted(
            values.items(),
            key=lambda item: item[1],
            reverse=descending,
        )

        ranks = {}

        previous_value = None

        previous_rank = 0

        for index, (ticker, value) in enumerate(
            ordered,
            start=1,
        ):

            rank = (
                previous_rank
                if value == previous_value
                else index
            )

            ranks[ticker] = rank

            previous_value = value

            previous_rank = rank

        rankings[metric] = ranks

    return rankings
