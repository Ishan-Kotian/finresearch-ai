from datetime import date
import math

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.settings import (
    MARKET_SUPPORTED_TICKERS,
    MARKET_VERSION,
)


class MarketComparisonRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    tickers: list[str] = Field(
        min_length=2,
        max_length=5,
    )

    start_date: date
    end_date: date
    as_of: date

    price_type: str = "adj_close"

    benchmark_ticker: str | None = None

    weights: dict[str, float] | None = None

    risk_free_rate: float = Field(
        default=0.0,
        gt=-1,
        le=1,
        allow_inf_nan=False,
    )

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        values = [
            value.strip().upper()
            for value in values
        ]

        if len(values) != len(set(values)):
            raise ValueError("Duplicate tickers")

        if not set(values).issubset(
            MARKET_SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported ticker")

        return values

    @model_validator(mode="after")
    def validate_request(self):

        for ticker in self.tickers:

            MarketHistoryRequest(
                ticker=ticker,
                start_date=self.start_date,
                end_date=self.end_date,
                as_of=self.as_of,
                price_type=self.price_type,
            )

        if self.benchmark_ticker is not None:

            self.benchmark_ticker = (
                self.benchmark_ticker.strip().upper()
            )

            if self.benchmark_ticker not in self.tickers:
                raise ValueError(
                    "Benchmark must be in company scope"
                )

        if self.weights is not None:

            if set(self.weights) != set(self.tickers):
                raise ValueError(
                    "Weights must match requested tickers"
                )

            if any(
                not math.isfinite(weight)
                or weight < 0
                or weight > 1
                for weight in self.weights.values()
            ):
                raise ValueError("Invalid weights")

            if not math.isclose(
                sum(self.weights.values()),
                1.0,
                abs_tol=1e-8,
                rel_tol=0,
            ):
                raise ValueError(
                    "Portfolio weights must sum to one"
                )

        return self


class CompanyMarketStatistics(BaseModel):

    ticker: str

    cumulative_return: float

    annualized_volatility: float | None = None

    sharpe_ratio: float | None = None

    maximum_drawdown: float

    beta: float | None = None

    relative_return: float | None = None

    tracking_error: float | None = None

    information_ratio: float | None = None


class PortfolioStatistics(BaseModel):

    weights: dict[str, float]

    cumulative_return: float

    annualized_volatility: float | None = None

    sharpe_ratio: float | None = None

    maximum_drawdown: float

    diversification_ratio: float | None = None

    risk_contributions: dict[str, float] = Field(
        default_factory=dict
    )

    percentage_risk_contributions: dict[str, float] = Field(
        default_factory=dict
    )


class MarketComparisonResponse(BaseModel):

    request: MarketComparisonRequest

    status: MarketStatus

    company_statistics: list[
        CompanyMarketStatistics
    ] = Field(default_factory=list)

    correlation_matrix: dict[
        str, dict[str, float | None]
    ] = Field(default_factory=dict)

    covariance_matrix: dict[
        str, dict[str, float | None]
    ] = Field(default_factory=dict)

    portfolio: PortfolioStatistics | None = None

    common_observations: int = 0

    return_observations: int = 0

    dropped_observations: dict[str, int] = Field(
        default_factory=dict
    )

    first_observation: date | None = None

    last_observation: date | None = None

    warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    latency_ms: float = 0

    version: str = MARKET_VERSION
