from datetime import date
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from market.settings import MARKET_SUPPORTED_TICKERS


class MarketSecurityContext(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    request_id: str = Field(min_length=1)

    as_of: date

    tickers: tuple[str, ...] = Field(
        min_length=1,
        max_length=5,
    )

    max_tool_calls: int = Field(
        default=8,
        ge=1,
        le=20,
    )

    max_payload_bytes: int = Field(
        default=250_000,
        ge=1024,
        le=2_000_000,
    )

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        normalized = tuple(
            ticker.strip().upper()
            for ticker in values
        )

        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate tickers")

        if not set(normalized).issubset(
            MARKET_SUPPORTED_TICKERS
        ):
            raise ValueError("Unsupported ticker")

        return normalized


class MarketSecuritySession(BaseModel):

    model_config = ConfigDict(extra="forbid")

    context: MarketSecurityContext

    attempted_calls: int = 0

    executed_calls: int = 0

    blocked_calls: int = 0

    duplicate_calls: int = 0

    seen_calls: set[str] = Field(
        default_factory=set
    )


class GuardedMarketResult(BaseModel):

    tool_name: str

    status: str

    executed: bool = False

    data: dict[str, Any] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = 0.0

    payload_bytes: int = 0
