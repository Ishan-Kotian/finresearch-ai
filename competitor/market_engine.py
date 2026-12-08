import hashlib
import json
import logging
import time

import numpy as np
import pandas as pd

from competitor.market_schemas import (
    MarketPeerRequest,
    MarketPeerResponse,
    MarketPeerEvidence,
    PeerHistoryPoint,
)

from competitor.market_calculations import (
    prices_to_returns,
    wealth_index,
    equal_weight_returns,
    performance,
    relative_performance,
    rolling_relative,
    rank_companies,
)

from competitor.taxonomy import CompetitorStatus

from competitor.settings import COMPETITOR_LIMITATIONS

from market.history_store import HistoricalMarketStore

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.settings import MARKET_DATA_LIMITATIONS


logger = logging.getLogger(__name__)


MARKET_PEER_LIMITATIONS = list(dict.fromkeys([
    *COMPETITOR_LIMITATIONS,
    *MARKET_DATA_LIMITATIONS,

    "Peer portfolio is equally weighted and "
    "rebalanced after each observed return interval.",

    "Transaction costs, taxes and slippage are excluded.",

    "Benchmark is a custom research portfolio, "
    "not a published market index.",

    "Annualization assumes 252 trading sessions.",

    "Common trading dates are aligned without "
    "forward filling or interpolation.",

    "Exchange-calendar completeness is not independently audited.",

    "Series fingerprints establish reproducibility, "
    "not independent source authenticity.",

    "Adjusted prices may contain retrospective adjustments.",
]))


def series_fingerprint(ticker, series, price_type):

    payload = {
        "ticker": ticker,
        "price_type": price_type,
        "observations": [
            [index.date().isoformat(), float(value).hex()]
            for index, value in series.items()
        ],
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


class MarketPeerEngine:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else HistoricalMarketStore.from_parquet()
        )

    def load_series(self, ticker, request):

        history_request = MarketHistoryRequest(
            ticker=ticker,
            start_date=request.start_date,
            end_date=request.end_date,
            as_of=request.as_of,
            price_type=request.price_type,
        )

        result = self.store.retrieve(
            history_request
        )

        if result.request != history_request:

            raise ValueError("Market request mismatch")

        if result.status not in {
            MarketStatus.SUCCESS,
            MarketStatus.PARTIAL,
        }:

            return None, result

        dates = []

        prices = []

        for item in result.observations:

            if item.ticker != ticker:

                raise ValueError("Market scope violation")

            if not (
                request.start_date
                <= item.date
                <= request.end_date
                <= request.as_of
            ):

                raise ValueError("Market cutoff violation")

            value = getattr(
                item,
                request.price_type.value,
            )

            if (
                value is None
                or not np.isfinite(value)
                or value <= 0
            ):

                raise ValueError("Invalid market price")

            dates.append(pd.Timestamp(item.date))

            prices.append(float(value))

        series = pd.Series(
            prices,
            index=pd.DatetimeIndex(dates),
            name=ticker,
            dtype="float64",
        )

        if (
            series.index.has_duplicates
            or not series.index.is_monotonic_increasing
        ):

            raise ValueError("Invalid market date ordering")

        if len(series) != result.total_observations:

            raise ValueError("Observation count mismatch")

        return series, result

    def analyze(self, request):

        started = time.perf_counter()

        request = MarketPeerRequest.model_validate(
            request.model_dump(mode="python")
        )

        tickers = [
            request.target,
            *request.peers,
        ]

        warnings = []

        partial = False

        def empty_response(status, reason):

            return MarketPeerResponse(
                request=request,
                status=status,
                warnings=[*warnings, reason],
                limitations=MARKET_PEER_LIMITATIONS,
                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        try:

            series_map = {}

            for ticker in tickers:

                series, result = self.load_series(
                    ticker,
                    request,
                )

                warnings.extend([
                    f"{ticker}: {message}"
                    for message in result.warnings
                ])

                if series is None:

                    status_map = {
                        MarketStatus.BLOCKED:
                            CompetitorStatus.BLOCKED,

                        MarketStatus.FAILED:
                            CompetitorStatus.FAILED,
                    }

                    return empty_response(
                        status_map.get(
                            result.status,
                            CompetitorStatus.UNAVAILABLE,
                        ),
                        f"{ticker}: market series unavailable",
                    )

                if len(series) < 2:

                    return empty_response(
                        CompetitorStatus.UNAVAILABLE,
                        f"{ticker}: insufficient observations",
                    )

                if result.status == MarketStatus.PARTIAL:

                    partial = True

                series_map[ticker] = series

            aligned = pd.concat(
                [
                    series_map[ticker]
                    for ticker in tickers
                ],
                axis=1,
                join="inner",
            ).sort_index()

            if len(aligned) < 2:

                return empty_response(
                    CompetitorStatus.UNAVAILABLE,
                    "Insufficient common market dates",
                )

            dropped = {
                ticker: (
                    len(series_map[ticker])
                    - len(aligned)
                )
                for ticker in tickers
            }

            if any(dropped.values()):

                # Do not silently treat returns spanning
                # missing observations as daily returns.

                return empty_response(
                    CompetitorStatus.UNAVAILABLE,
                    "Market calendars differ; comparison "
                    "withheld to avoid irregular return intervals",
                )

            returns = {
                ticker: prices_to_returns(
                    aligned[ticker].to_numpy()
                )
                for ticker in tickers
            }

            peer_matrix = np.column_stack([
                returns[ticker]
                for ticker in request.peers
            ])

            peer_returns = equal_weight_returns(
                peer_matrix
            )

            target_returns = returns[
                request.target
            ]

            companies = [
                performance(
                    ticker,
                    returns[ticker],
                    request.risk_free_rate,
                )
                for ticker in tickers
            ]

            benchmark = performance(
                "PEER_BENCHMARK",
                peer_returns,
                request.risk_free_rate,
            )

            relative = relative_performance(
                target_returns,
                peer_returns,
            )

            if any(
                item.annualized_volatility is None
                or item.sharpe_ratio is None
                for item in [*companies, benchmark]
            ):

                partial = True

                warnings.append(
                    "Some risk-adjusted metrics are undefined"
                )

            if any(
                value is None
                for value in [
                    relative.beta,
                    relative.correlation,
                    relative.tracking_error,
                    relative.information_ratio,
                    relative.rolling_relative_20,
                    relative.rolling_relative_60,
                ]
            ):

                partial = True

                warnings.append(
                    "Some relative metrics require more "
                    "observations or nonzero variance"
                )

            evidence = [
                MarketPeerEvidence(
                    ticker=ticker,
                    first_observation=aligned.index[0].date(),
                    last_observation=aligned.index[-1].date(),
                    observations=len(aligned),
                    price_type=request.price_type,
                    series_sha256=series_fingerprint(
                        ticker,
                        aligned[ticker],
                        request.price_type.value,
                    ),
                )
                for ticker in tickers
            ]

            history = []

            if request.include_history:

                target_wealth = wealth_index(
                    target_returns
                )

                peer_wealth = wealth_index(
                    peer_returns
                )

                normalized = (
                    aligned / aligned.iloc[0] * 100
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

                for index, timestamp in enumerate(
                    aligned.index
                ):

                    history.append(
                        PeerHistoryPoint(
                            date=timestamp.date(),

                            normalized_prices={
                                ticker: float(
                                    normalized.iloc[index][ticker]
                                )
                                for ticker in tickers
                            },

                            peer_index=float(
                                peer_wealth[index] * 100
                            ),

                            relative_index=float(
                                target_wealth[index]
                                / peer_wealth[index]
                                * 100
                            ),

                            rolling_relative_20=rolling_20[index],

                            rolling_relative_60=rolling_60[index],
                        )
                    )

            return MarketPeerResponse(
                request=request,

                status=(
                    CompetitorStatus.PARTIAL
                    if partial
                    else CompetitorStatus.SUCCESS
                ),

                companies=companies,

                benchmark=benchmark,

                relative=relative,

                peer_weights={
                    ticker: 1 / len(request.peers)
                    for ticker in request.peers
                },

                rankings=rank_companies(companies),

                evidence=evidence,

                history=history,

                common_observations=len(aligned),

                dropped_observations=dropped,

                warnings=list(dict.fromkeys(warnings)),

                limitations=MARKET_PEER_LIMITATIONS,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        except Exception as error:

            logger.exception(
                "Market peer benchmarking failed"
            )

            return empty_response(
                CompetitorStatus.FAILED,
                f"Market comparison failed: "
                f"{type(error).__name__}",
            )
