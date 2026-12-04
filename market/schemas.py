from datetime import date
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from market.settings import (
    MARKET_SUPPORTED_TICKERS,
    MARKET_VERSION,
)


class MarketStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"


class MarketPriceType(str, Enum):

    CLOSE = "close"

    ADJUSTED_CLOSE = "adj_close"


class MarketHistoryRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    ticker: str

    start_date: date

    end_date: date

    as_of: date

    price_type: MarketPriceType = (
        MarketPriceType.ADJUSTED_CLOSE
    )

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, value):

        value = value.strip().upper()

        if value not in MARKET_SUPPORTED_TICKERS:

            raise ValueError(
                f"Unsupported ticker: {value}"
            )

        return value

    @model_validator(mode="after")
    def validate_dates(self):

        if self.start_date > self.end_date:

            raise ValueError(
                "Start date exceeds end date"
            )

        if self.end_date > self.as_of:

            raise ValueError(
                "End date exceeds information cutoff"
            )

        return self


class MarketObservation(BaseModel):

    ticker: str

    date: date

    open: float

    high: float

    low: float

    close: float

    adj_close: float | None = None

    volume: int


class MarketHistoryResponse(BaseModel):

    request: MarketHistoryRequest

    status: MarketStatus

    observations: list[MarketObservation] = Field(
        default_factory=list
    )

    total_observations: int = 0

    first_observation: date | None = None

    last_observation: date | None = None

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0

    version: str = MARKET_VERSION
