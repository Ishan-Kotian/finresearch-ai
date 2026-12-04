from datetime import date

from pydantic import BaseModel, Field

from market.schemas import (
    MarketHistoryRequest,
    MarketStatus,
)

from market.settings import MARKET_VERSION


class TechnicalIndicatorRequest(MarketHistoryRequest):

    include_history: bool = False


class TechnicalIndicatorSnapshot(BaseModel):

    date: date

    price: float

    sma_20: float | None = None

    sma_50: float | None = None

    sma_200: float | None = None

    ema_12: float | None = None

    ema_26: float | None = None

    rsi_14: float | None = None

    macd: float | None = None

    macd_signal: float | None = None

    macd_histogram: float | None = None

    bollinger_upper: float | None = None

    bollinger_middle: float | None = None

    bollinger_lower: float | None = None

    atr_14: float | None = None

    obv: float | None = None

    roc_10: float | None = None

    roc_20: float | None = None

    rolling_volatility_20: float | None = None

    rolling_volatility_60: float | None = None

    rolling_drawdown_252: float | None = None


class TechnicalIndicatorResponse(BaseModel):

    request: TechnicalIndicatorRequest

    status: MarketStatus

    snapshot: TechnicalIndicatorSnapshot | None = None

    history: list[TechnicalIndicatorSnapshot] = Field(
        default_factory=list
    )

    total_observations: int = 0

    warmup_observations: int = 0

    available_indicators: int = 0

    unavailable_indicators: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = MARKET_VERSION
