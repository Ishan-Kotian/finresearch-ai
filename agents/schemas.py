from datetime import date
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from agents.settings import (
    AGENT_SUPPORTED_TICKERS,
    AGENT_MAX_QUESTION_LENGTH,
)


class AgentName(str, Enum):

    SUPERVISOR = "supervisor"

    FINANCIAL = "financial_analyst"

    SEC_RESEARCH = "sec_research"

    MARKET = "market_analyst"

    RISK = "risk_analyst"

    COMPETITOR = "competitor_analyst"

    NEWS = "news_analyst"

    CRITIC = "critic"

    REPORT = "report"


class AgentStatus(str, Enum):

    PENDING = "pending"

    RUNNING = "running"

    SUCCESS = "success"

    PARTIAL = "partial"

    BLOCKED = "blocked"

    FAILED = "failed"

    UNAVAILABLE = "unavailable"


class AgentResearchRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=3,
        max_length=AGENT_MAX_QUESTION_LENGTH,
    )

    tickers: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    as_of: date

    mode: str = Field(
        default="fast",
        pattern="^(fast|deep)$",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if len(value) < 3:
            raise ValueError("Question is too short")

        return value

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        normalized = [
            value.strip().upper()
            for value in values
        ]

        if any(
            ticker not in AGENT_SUPPORTED_TICKERS
            for ticker in normalized
        ):
            raise ValueError("Unsupported company")

        return list(dict.fromkeys(normalized))


class AgentTask(BaseModel):

    task_id: str = Field(
        default_factory=lambda: uuid4().hex
    )

    agent: AgentName

    objective: str = Field(min_length=3)

    tickers: list[str] = Field(
        default_factory=list
    )

    parameters: dict[str, Any] = Field(
        default_factory=dict
    )

    status: AgentStatus = AgentStatus.PENDING


class AgentResult(BaseModel):

    task_id: str

    agent: AgentName

    status: AgentStatus

    summary: str = ""

    data: dict[str, Any] = Field(
        default_factory=dict
    )

    sources: list[dict[str, Any]] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = Field(
        default=0,
        ge=0,
    )


class AgentToolCall(BaseModel):

    tool_name: str

    arguments: dict[str, Any]

    status: str

    latency_ms: float = Field(
        default=0,
        ge=0,
    )


class AgentEvent(BaseModel):

    node: str

    event: str

    details: str = ""


class AgentResearchResponse(BaseModel):

    request_id: str

    question: str

    status: AgentStatus

    answer: str = ""

    results: list[AgentResult] = Field(
        default_factory=list
    )

    tool_calls: list[AgentToolCall] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )
