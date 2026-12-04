import time

import pandas as pd

from market.settings import (
    MARKET_VALIDATED_PATH,
    MARKET_DATA_LIMITATIONS,
)

from market.schemas import (
    MarketHistoryResponse,
    MarketObservation,
    MarketStatus,
)


class HistoricalMarketStore:

    def __init__(self, data):

        self.data = data.copy()

        self.data["date"] = pd.to_datetime(
            self.data["date"],
            errors="raise",
        ).dt.normalize()

        if self.data.duplicated(
            ["ticker", "date"]
        ).any():

            raise ValueError(
                "Market store contains duplicate observations"
            )

        self.data = self.data.sort_values(
            ["ticker", "date"]
        ).reset_index(drop=True)

        self.company_data = {

            ticker: frame.reset_index(drop=True)

            for ticker, frame in (
                self.data.groupby("ticker")
            )
        }

    @classmethod
    def from_parquet(
        cls,
        path=MARKET_VALIDATED_PATH,
    ):

        return cls(
            pd.read_parquet(path)
        )

    def retrieve(self, request):

        started = time.perf_counter()

        warnings = []

        frame = self.company_data.get(
            request.ticker
        )

        def unavailable(reason):

            return MarketHistoryResponse(

                request=request,

                status=MarketStatus.UNAVAILABLE,

                warnings=[reason],

                limitations=MARKET_DATA_LIMITATIONS,

                latency_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

        if frame is None:

            return unavailable(
                "Company market data unavailable"
            )

        start = pd.Timestamp(
            request.start_date
        )

        end = pd.Timestamp(
            request.end_date
        )

        cutoff = pd.Timestamp(
            request.as_of
        )

        selected = frame.loc[

            frame["date"].ge(start)

            & frame["date"].le(end)

            & frame["date"].le(cutoff)

        ].copy()

        if selected.empty:

            return unavailable(
                "No observations in requested date range"
            )

        price_column = request.price_type.value

        if selected[price_column].isna().any():

            return unavailable(
                "Requested price series contains missing "
                "observations; no implicit price substitution"
            )

        observations = []

        for row in selected.itertuples(
            index=False
        ):

            observations.append(

                MarketObservation(

                    ticker=row.ticker,

                    date=row.date.date(),

                    open=float(row.open),

                    high=float(row.high),

                    low=float(row.low),

                    close=float(row.close),

                    adj_close=(

                        None

                        if pd.isna(row.adj_close)

                        else float(row.adj_close)
                    ),

                    volume=int(row.volume),
                )
            )

        status = MarketStatus.SUCCESS

        if (

            start < frame["date"].min()

            or end > frame["date"].max()
        ):

            status = MarketStatus.PARTIAL

            warnings.append(
                "Requested period extends beyond "
                "available dataset coverage"
            )

        return MarketHistoryResponse(

            request=request,

            status=status,

            observations=observations,

            total_observations=len(observations),

            first_observation=observations[0].date,

            last_observation=observations[-1].date,

            warnings=warnings,

            limitations=MARKET_DATA_LIMITATIONS,

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
