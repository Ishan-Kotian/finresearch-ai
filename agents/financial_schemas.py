from typing import Any
from enum import Enum

from pydantic import BaseModel, Field


class FinancialAgentStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    BLOCKED = "blocked"

    UNAVAILABLE = "unavailable"

    FAILED = "failed"

    CLARIFICATION_REQUIRED = "clarification_required"


class FinancialToolExecution(BaseModel):

    call_id: str

    tool_name: str

    arguments: dict[str, Any]

    status: str

    executed: bool = False

    data: dict[str, Any] = Field(default_factory=dict)

    warnings: list[str] = Field(default_factory=list)

    latency_ms: float = 0


class FinancialAgentTelemetry(BaseModel):

    model_calls: int = 0

    tool_attempts: int = 0

    executed_tools: int = 0

    successful_tools: int = 0

    partial_tools: int = 0

    blocked_tools: int = 0

    error_tools: int = 0

    duplicate_calls: int = 0

    inference_latency_ms: float = 0

    tool_latency_ms: float = 0

    total_latency_ms: float = 0


class FinancialAgentResponse(BaseModel):

    request_id: str

    question: str

    tickers: list[str]

    as_of: str

    status: FinancialAgentStatus

    answer: str

    executions: list[FinancialToolExecution] = Field(
        default_factory=list
    )

    sources: list[dict[str, Any]] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(default_factory=list)

    telemetry: FinancialAgentTelemetry = Field(
        default_factory=FinancialAgentTelemetry
    )

    version: str = "1.0.0"
