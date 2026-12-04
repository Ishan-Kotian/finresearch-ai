from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ConfigDict

from market.settings import MARKET_VERSION


class MarketToolStatus(str, Enum):

    SUCCESS = "success"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    BLOCKED = "blocked"
    ERROR = "error"


class MarketToolResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    tool_name: str

    status: MarketToolStatus

    data: dict[str, Any] = Field(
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
