from pydantic import ConfigDict, model_validator

from market.schemas import MarketHistoryRequest

from market.analytics_schemas import (
    MarketAnalyticsRequest,
)

from market.technical_schemas import (
    TechnicalIndicatorRequest,
)

from market.comparison_schemas import (
    MarketComparisonRequest,
)


class HistoryToolInput(MarketHistoryRequest):

    model_config = ConfigDict(extra="forbid")


class PerformanceToolInput(MarketAnalyticsRequest):

    model_config = ConfigDict(extra="forbid")


class TechnicalToolInput(TechnicalIndicatorRequest):

    model_config = ConfigDict(extra="forbid")


class ComparisonToolInput(MarketComparisonRequest):

    model_config = ConfigDict(extra="forbid")


class RelativePerformanceToolInput(ComparisonToolInput):

    benchmark_ticker: str

    @model_validator(mode="after")
    def validate_benchmark(self):

        if self.benchmark_ticker not in self.tickers:

            raise ValueError(
                "Benchmark must belong to the requested universe"
            )

        return self
