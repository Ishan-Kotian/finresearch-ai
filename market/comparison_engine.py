import time

import numpy as np
import pandas as pd

from market.history_store import HistoricalMarketStore

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.comparison_schemas import (
    MarketComparisonResponse,
    CompanyMarketStatistics,
    PortfolioStatistics,
)

from market import calculations as calc
from market import comparison_calculations as cc


MINIMUM_RETURN_OBSERVATIONS = 20


def serialize_matrix(frame):

    return {
        row: {
            column: (
                float(frame.loc[row, column])
                if np.isfinite(
                    frame.loc[row, column]
                )
                else None
            )
            for column in frame.columns
        }
        for row in frame.index
    }


class MarketComparisonEngine:

    def __init__(self, store=None):

        self.store = (
            store if store is not None
            else HistoricalMarketStore.from_parquet()
        )

    def analyze(self, request):

        started = time.perf_counter()

        warnings = []

        limitations = [

            "Historical retrospective analytics; "
            "vendor point-in-time snapshots are unavailable.",

            "Portfolio weights are constant through "
            "daily rebalancing.",

            "Transaction costs, taxes and slippage "
            "are excluded.",

            "Annualization assumes 252 trading days.",

            "Returns use common observation dates "
            "without forward filling.",

            "Exchange-calendar completeness "
            "has not been independently verified.",

            "Benchmark beta is relative to the "
            "selected company, not the broad market.",
        ]

        def response(status, **kwargs):

            return MarketComparisonResponse(

                request=request,

                status=status,

                warnings=warnings,

                limitations=limitations,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,

                **kwargs,
            )

        prices = {}

        partial = False

        for ticker in request.tickers:

            history = self.store.retrieve(

                MarketHistoryRequest(

                    ticker=ticker,

                    start_date=request.start_date,

                    end_date=request.end_date,

                    as_of=request.as_of,

                    price_type=request.price_type,
                )
            )

            warnings.extend(history.warnings)

            if history.status not in {

                MarketStatus.SUCCESS,

                MarketStatus.PARTIAL,
            }:

                warnings.append(
                    f"Required history unavailable: {ticker}"
                )

                return response(history.status)

            if history.status == MarketStatus.PARTIAL:
                partial = True

            if any(

                row.ticker != ticker

                or row.date < request.start_date

                or row.date > request.end_date

                or row.date > request.as_of

                for row in history.observations
            ):

                warnings.append(
                    f"Integrity violation: {ticker}"
                )

                return response(
                    MarketStatus.BLOCKED
                )

            prices[ticker] = pd.Series(

                [
                    getattr(
                        row,
                        request.price_type,
                    )
                    for row in history.observations
                ],

                index=pd.DatetimeIndex([
                    row.date
                    for row in history.observations
                ]),

                dtype=float,
            )

        try:

            aligned, dropped = cc.align_prices(
                prices
            )

        except ValueError as error:

            warnings.append(str(error))

            return response(MarketStatus.BLOCKED)

        coverage = {

            "common_observations": len(aligned),

            "return_observations": max(
                len(aligned) - 1,
                0,
            ),

            "dropped_observations": dropped,

            "first_observation": (
                aligned.index[0].date()
                if len(aligned)
                else None
            ),

            "last_observation": (
                aligned.index[-1].date()
                if len(aligned)
                else None
            ),
        }

        if len(aligned) - 1 < (
            MINIMUM_RETURN_OBSERVATIONS
        ):

            warnings.append(
                "At least 20 common return "
                "observations required"
            )

            return response(
                MarketStatus.UNAVAILABLE,
                **coverage,
            )

        if any(dropped.values()):

            partial = True

            warnings.append(
                "Unmatched observations excluded; "
                "some return intervals may span "
                "multiple trading sessions"
            )

        returns = cc.aligned_returns(aligned)

        correlation = serialize_matrix(
            cc.correlation_matrix(returns)
        )

        covariance = serialize_matrix(
            cc.annualized_covariance(returns)
        )

        if any(
            value is None
            for row in correlation.values()
            for value in row.values()
        ):

            partial = True

            warnings.append(
                "Some correlations are undefined"
            )

        company_statistics = []

        for ticker in request.tickers:

            asset = returns[ticker]

            price = aligned[ticker]

            beta = None
            relative = None
            tracking = None
            information = None

            benchmark = request.benchmark_ticker

            if benchmark is not None:

                beta = cc.calculate_beta(
                    asset,
                    returns[benchmark],
                )

                relative = cc.relative_return(
                    price,
                    aligned[benchmark],
                )

                tracking = cc.tracking_error(
                    asset,
                    returns[benchmark],
                )

                information = cc.information_ratio(
                    asset,
                    returns[benchmark],
                )

            company_statistics.append(

                CompanyMarketStatistics(

                    ticker=ticker,

                    cumulative_return=(
                        calc.cumulative_return(price)
                    ),

                    annualized_volatility=(
                        calc.annualized_volatility(asset)
                    ),

                    sharpe_ratio=calc.sharpe_ratio(
                        asset,
                        request.risk_free_rate,
                    ),

                    maximum_drawdown=(
                        calc.maximum_drawdown(price)
                    ),

                    beta=beta,

                    relative_return=relative,

                    tracking_error=tracking,

                    information_ratio=information,
                )
            )

        weights = request.weights

        if weights is None:

            weights = {
                ticker: 1 / len(request.tickers)
                for ticker in request.tickers
            }

        portfolio_returns = cc.portfolio_returns(
            returns,
            weights,
        )

        wealth = cc.portfolio_wealth(
            portfolio_returns
        )

        attribution = cc.risk_attribution(
            returns,
            weights,
        )

        portfolio = PortfolioStatistics(

            weights=weights,

            cumulative_return=(
                calc.cumulative_return(wealth)
            ),

            annualized_volatility=(
                calc.annualized_volatility(
                    portfolio_returns
                )
            ),

            sharpe_ratio=calc.sharpe_ratio(
                portfolio_returns,
                request.risk_free_rate,
            ),

            maximum_drawdown=(
                calc.maximum_drawdown(wealth)
            ),

            **attribution,
        )

        if portfolio.diversification_ratio is None:

            partial = True

            warnings.append(
                "Portfolio risk attribution undefined"
            )

        return response(

            MarketStatus.PARTIAL
            if partial
            else MarketStatus.SUCCESS,

            company_statistics=company_statistics,

            correlation_matrix=correlation,

            covariance_matrix=covariance,

            portfolio=portfolio,

            **coverage,
        )
