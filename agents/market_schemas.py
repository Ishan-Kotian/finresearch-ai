from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from agents.schemas import AgentResearchRequest

from agents.market_security_schemas import (
    GuardedMarketResult,
)


MARKET_AGENT_VERSION = "1.0.0"


class MarketAgentStatus(str, Enum):

    SUCCESS = "success"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    CLARIFICATION_REQUIRED = "clarification_required"


class MarketResearchRequest(AgentResearchRequest):
    pass


class MarketAgentTelemetry(BaseModel):

    model_calls: int = 0

    resolver_latency_ms: float = 0.0

    tool_latency_ms: float = 0.0

    total_latency_ms: float = 0.0

    attempted_calls: int = 0

    executed_calls: int = 0

    blocked_calls: int = 0

    duplicate_calls: int = 0

    payload_bytes: int = 0


class MarketResearchResponse(BaseModel):

    request_id: str

    question: str

    tickers: list[str]

    as_of: date

    status: MarketAgentStatus

    answer: str = ""

    selected_tool: str | None = None

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )

    execution: GuardedMarketResult | None = None

    sources: list[dict[str, Any]] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    telemetry: MarketAgentTelemetry = Field(
        default_factory=MarketAgentTelemetry
    )

    version: str = MARKET_AGENT_VERSION
