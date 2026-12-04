import time

import numpy as np
import pandas as pd

from market.history_store import (
    HistoricalMarketStore,
)

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.technical_schemas import (
    TechnicalIndicatorResponse,
    TechnicalIndicatorSnapshot,
)

from market.technical_indicators import (
    calculate_indicators,
)

from market.settings import (
    MARKET_DATA_LIMITATIONS,
)


INDICATOR_FIELDS = [

    name

    for name in (
        TechnicalIndicatorSnapshot.model_fields
    )

    if name not in {"date", "price"}
]


class TechnicalIndicatorEngine:

    def __init__(self, store=None):

        self.store = (
            store if store is not None
            else HistoricalMarketStore.from_parquet()
        )

    def analyze(self, request):

        started = time.perf_counter()

        warnings = []

        limitations = list(
            MARKET_DATA_LIMITATIONS
        )

        limitations.extend([

            "Indicators describe historical price behavior.",

            "ATR uses original OHLC prices.",

            "OBV starts at zero at the beginning "
            "of available history.",

            "EMA uses recursive exponential weighting.",

            "Rolling drawdown is relative to the "
            "highest price in the trailing 252 observations.",

            "Missing exchange sessions have not "
            "been independently audited.",
        ])

        def response(status, **kwargs):

            return TechnicalIndicatorResponse(

                request=request,

                status=status,

                warnings=warnings,

                limitations=limitations,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,

                **kwargs,
            )

        company = self.store.company_data.get(
            request.ticker
        )

        if company is None or company.empty:

            warnings.append(
                "Company history unavailable"
            )

            return response(
                MarketStatus.UNAVAILABLE
            )

        earliest = company["date"].min().date()

        latest = company["date"].max().date()

        if request.end_date < earliest:

            warnings.append(
                "Requested period predates dataset"
            )

            return response(
                MarketStatus.UNAVAILABLE
            )

        history = self.store.retrieve(

            MarketHistoryRequest(

                ticker=request.ticker,

                start_date=earliest,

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

            return response(history.status)

        if any(

            row.ticker != request.ticker

            or row.date > request.end_date

            or row.date > request.as_of

            for row in history.observations
        ):

            warnings.append(
                "Observation integrity violation"
            )

            return response(
                MarketStatus.BLOCKED
            )

        frame = pd.DataFrame([

            row.model_dump()

            for row in history.observations
        ])

        frame["date"] = pd.to_datetime(
            frame["date"]
        )

        if (
            frame["date"].duplicated().any()
            or not frame["date"].is_monotonic_increasing
        ):

            warnings.append(
                "Invalid observation ordering"
            )

            return response(
                MarketStatus.BLOCKED
            )

        calculated = calculate_indicators(

            frame,

            price_column=request.price_type.value,
        )

        start = pd.Timestamp(
            request.start_date
        )

        end = pd.Timestamp(
            request.end_date
        )

        warmup = int(
            calculated["date"].lt(start).sum()
        )

        selected = calculated.loc[

            calculated["date"].ge(start)

            & calculated["date"].le(end)
        ]

        if selected.empty:

            warnings.append(
                "No observations inside requested period"
            )

            return response(
                MarketStatus.UNAVAILABLE
            )

        def to_snapshot(row):

            payload = {

                "date": row["date"].date(),

                "price": float(row["price"]),
            }

            for field in INDICATOR_FIELDS:

                value = row[field]

                payload[field] = (

                    float(value)

                    if pd.notna(value)
                    and np.isfinite(value)

                    else None
                )

            return TechnicalIndicatorSnapshot(
                **payload
            )

        snapshot = to_snapshot(
            selected.iloc[-1]
        )

        unavailable = [

            name

            for name in INDICATOR_FIELDS

            if getattr(snapshot, name) is None
        ]

        status = MarketStatus.SUCCESS

        if unavailable:

            status = MarketStatus.PARTIAL

            warnings.append(
                "Some indicators require additional "
                "historical observations"
            )

        if (
            request.start_date < earliest
            or request.end_date > latest
        ):

            status = MarketStatus.PARTIAL

            warnings.append(
                "Requested period exceeds dataset coverage"
            )

        snapshots = []

        if request.include_history:

            snapshots = [

                to_snapshot(row)

                for _, row in selected.iterrows()
            ]

            if any(
                getattr(item, name) is None
                for item in snapshots
                for name in INDICATOR_FIELDS
            ):

                status = MarketStatus.PARTIAL

                warnings.append(
                    "Some historical snapshots contain "
                    "unavailable warm-up indicators"
                )

        return response(

            status,

            snapshot=snapshot,

            history=snapshots,

            total_observations=len(selected),

            warmup_observations=warmup,

            available_indicators=(
                len(INDICATOR_FIELDS)
                - len(unavailable)
            ),

            unavailable_indicators=unavailable,
        )
