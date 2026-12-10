from datetime import date
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from competitor.schemas import normalize_ticker

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
    UnifiedCompetitorResponse,
)

from agents.competitor_settings import (
    COMPETITOR_AGENT_VERSION,
    COMPETITOR_AGENT_LIMITATIONS,
)


class CompetitorAgentStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"

    CLARIFICATION_REQUIRED = "clarification_required"


class CompetitorSecurityContext(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    as_of: date

    allowed_tickers: tuple[str, ...] = Field(
        min_length=2,
        max_length=5,
    )

    @field_validator("allowed_tickers")
    @classmethod
    def validate_tickers(cls, values):

        normalized = tuple(
            normalize_ticker(value)
            for value in values
        )

        if len(normalized) != len(set(normalized)):
            raise ValueError("Duplicate trusted company scope")

        return normalized


class CompetitorAgentRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    research: UnifiedCompetitorRequest

    context: CompetitorSecurityContext


class CompetitorAgentTelemetry(BaseModel):

    model_config = ConfigDict(extra="forbid")

    engine_calls: int = Field(default=0, ge=0, le=1)

    routing_llm_calls: int = Field(default=0, ge=0, le=0)

    engine_latency_ms: FiniteFloat = Field(default=0, ge=0)

    total_latency_ms: FiniteFloat = Field(default=0, ge=0)

    payload_bytes: int = Field(default=0, ge=0)

    validation_performed: bool = False

    executed_nodes: list[str] = Field(default_factory=list)


class CompetitorAgentResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    request_id: str

    request: CompetitorAgentRequest

    status: CompetitorAgentStatus

    answer: str

    selected_domains: list[str] = Field(default_factory=list)

    data: UnifiedCompetitorResponse | None = None

    warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(
        default_factory=lambda: list(
            COMPETITOR_AGENT_LIMITATIONS
        )
    )

    telemetry: CompetitorAgentTelemetry

    version: str = COMPETITOR_AGENT_VERSION

    @model_validator(mode="after")
    def validate_publication(self):

        accepted = self.status in {
            CompetitorAgentStatus.SUCCESS,
            CompetitorAgentStatus.PARTIAL,
        }

        if accepted:

            if self.data is None:
                raise ValueError("Accepted result requires data")

            if not self.telemetry.validation_performed:
                raise ValueError("Publication validation required")

            if self.telemetry.engine_calls != 1:
                raise ValueError("Invalid engine call count")

            if self.data.request != self.request.research:
                raise ValueError("Research request mismatch")

            if self.data.status.value != self.status.value:
                raise ValueError("Response status mismatch")

            expected = [
                domain.value
                for domain in self.request.research.requested_domains
            ]

            if self.selected_domains != expected:
                raise ValueError("Domain plan mismatch")

            if self.data.request.as_of != self.request.context.as_of:
                raise ValueError("Information cutoff mismatch")

            if not set(self.data.request.tickers).issubset(
                self.request.context.allowed_tickers
            ):
                raise ValueError("Company scope violation")

        elif self.data is not None:

            raise ValueError("Rejected response contains data")

        return self
