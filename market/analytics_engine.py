import time

import numpy as np

from market.history_store import (
    HistoricalMarketStore,
)

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.analytics_schemas import (
    MarketAnalyticsResponse,
    MarketPerformanceMetrics,
)

from market import calculations as calc


FORMULAS = {

    "daily_return": "P[t] / P[t-1] - 1",

    "cumulative_return": "P[T] / P[0] - 1",

    "annualized_return": (
        "(P[T] / P[0]) ** (252 / n) - 1"
    ),

    "cagr": (
        "(P[T] / P[0]) ** (365.25 / days) - 1"
    ),

    "annualized_volatility": (
        "sample_std(daily_returns) * sqrt(252)"
    ),

    "sharpe_ratio": (
        "mean(daily_excess_returns) / "
        "sample_std(daily_returns) * sqrt(252)"
    ),

    "maximum_drawdown": (
        "min(price / running_peak - 1)"
    ),

    "sortino_ratio": (
        "annualized_mean_excess_return / "
        "annualized_downside_deviation"
    ),

    "calmar_ratio": (
        "CAGR / abs(maximum_drawdown)"
    ),

    "historical_var": (
        "empirical daily loss quantile"
    ),

    "expected_shortfall": (
        "fractionally weighted mean of worst-tail losses"
    ),
}


class MarketAnalyticsEngine:

    def __init__(self, store=None):

        self.store = (
            store if store is not None
            else HistoricalMarketStore.from_parquet()
        )

    def analyze(self, request):

        started = time.perf_counter()

        history_request = MarketHistoryRequest(

            ticker=request.ticker,

            start_date=request.start_date,

            end_date=request.end_date,

            as_of=request.as_of,

            price_type=request.price_type,
        )

        history = self.store.retrieve(
            history_request
        )

        warnings = list(history.warnings)

        limitations = list(history.limitations)

        limitations.extend([

            "Annualization assumes 252 trading days.",

            "Historical risk is not a future loss forecast.",

            "Exchange-calendar completeness has not "
            "been independently verified.",

            "Returns use the first and last available "
            "observations inside the requested period.",

            "Risk-free rate is a constant user-specified "
            "annual assumption.",
        ])

        def response(status, metrics=None):

            return MarketAnalyticsResponse(

                request=request,

                status=status,

                metrics=metrics,

                total_observations=(
                    history.total_observations
                ),

                return_observations=max(
                    0,
                    history.total_observations - 1,
                ),

                first_observation=(
                    history.first_observation
                ),

                last_observation=(
                    history.last_observation
                ),

                formulas=FORMULAS,

                warnings=warnings,

                limitations=limitations,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        if history.status not in {

            MarketStatus.SUCCESS,

            MarketStatus.PARTIAL,
        }:

            return response(history.status)

        if history.total_observations < 2:

            warnings.append(
                "At least two price observations required"
            )

            return response(
                MarketStatus.UNAVAILABLE
            )

        if any(
            row.ticker != request.ticker
            or row.date < request.start_date
            or row.date > request.end_date
            or row.date > request.as_of
            for row in history.observations
        ):

            warnings.append(
                "Market observation integrity violation"
            )

            return response(
                MarketStatus.BLOCKED
            )

        dates = [
            row.date
            for row in history.observations
        ]

        if any(
            current <= previous
            for previous, current
            in zip(dates, dates[1:])
        ):

            warnings.append(
                "Market observations are not strictly ordered"
            )

            return response(
                MarketStatus.BLOCKED
            )

        prices = np.asarray([

            getattr(
                row,
                request.price_type.value,
            )

            for row in history.observations

        ], dtype=float)

        returns = calc.daily_returns(
            prices
        )

        cagr = None

        annualized = None

        # Avoid extrapolating very short histories
        # into misleading annual performance estimates.

        if len(returns) >= 20:

            annualized = calc.annualized_return(
                prices
            )

        else:

            warnings.append(
                "Annualized return withheld: "
                "fewer than 20 return observations"
            )

        elapsed_days = (
            dates[-1] - dates[0]
        ).days

        if elapsed_days >= 365:

            cagr = calc.calculate_cagr(
                prices,
                dates[0],
                dates[-1],
            )

        else:

            warnings.append(
                "CAGR withheld: history shorter than one year"
            )

        drawdown = calc.maximum_drawdown(
            prices
        )

        var, expected_shortfall = (
            calc.historical_tail_risk(

                returns,

                request.confidence_level,
            )
        )

        if var is None:

            warnings.append(
                "Insufficient observations for "
                "historical tail-risk estimation"
            )

        stats = calc.distribution_statistics(
            returns
        )

        metrics = MarketPerformanceMetrics(

            initial_price=float(prices[0]),

            final_price=float(prices[-1]),

            cumulative_return=(
                calc.cumulative_return(prices)
            ),

            annualized_return=annualized,

            cagr=cagr,

            mean_daily_return=float(
                np.mean(returns)
            ),

            annualized_volatility=(
                calc.annualized_volatility(returns)
            ),

            downside_deviation=(
                calc.downside_deviation(
                    returns,
                    request.risk_free_rate,
                )
            ),

            sharpe_ratio=calc.sharpe_ratio(
                returns,
                request.risk_free_rate,
            ),

            sortino_ratio=calc.sortino_ratio(
                returns,
                request.risk_free_rate,
            ),

            calmar_ratio=calc.calmar_ratio(
                cagr,
                drawdown,
            ),

            maximum_drawdown=drawdown,

            current_drawdown=(
                calc.current_drawdown(prices)
            ),

            historical_var=var,

            expected_shortfall=expected_shortfall,

            best_daily_return=float(
                np.max(returns)
            ),

            worst_daily_return=float(
                np.min(returns)
            ),

            positive_day_ratio=float(
                np.mean(returns > 0)
            ),

            negative_day_ratio=float(
                np.mean(returns < 0)
            ),

            **stats,
        )

        status = history.status

        if any(
            value is None
            for value in metrics.model_dump().values()
        ):

            status = MarketStatus.PARTIAL

        return response(
            status,
            metrics,
        )
