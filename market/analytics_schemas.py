from datetime import date

from pydantic import BaseModel, Field

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.settings import (
    MARKET_VERSION,
    DEFAULT_RISK_FREE_RATE,
)


class MarketAnalyticsRequest(MarketHistoryRequest):

    risk_free_rate: float = Field(
        default=DEFAULT_RISK_FREE_RATE,
        gt=-1,
        le=1,
        allow_inf_nan=False,
    )

    confidence_level: float = Field(
        default=0.95,
        ge=0.90,
        le=0.99,
    )


class MarketPerformanceMetrics(BaseModel):

    initial_price: float

    final_price: float

    cumulative_return: float

    annualized_return: float | None = None

    cagr: float | None = None

    mean_daily_return: float

    annualized_volatility: float | None = None

    downside_deviation: float | None = None

    sharpe_ratio: float | None = None

    sortino_ratio: float | None = None

    calmar_ratio: float | None = None

    maximum_drawdown: float

    current_drawdown: float

    historical_var: float | None = None

    expected_shortfall: float | None = None

    best_daily_return: float

    worst_daily_return: float

    positive_day_ratio: float

    negative_day_ratio: float

    skewness: float | None = None

    excess_kurtosis: float | None = None


class MarketAnalyticsResponse(BaseModel):

    request: MarketAnalyticsRequest

    status: MarketStatus

    metrics: MarketPerformanceMetrics | None = None

    total_observations: int = 0

    return_observations: int = 0

    first_observation: date | None = None

    last_observation: date | None = None

    formulas: dict[str, str] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = MARKET_VERSION
