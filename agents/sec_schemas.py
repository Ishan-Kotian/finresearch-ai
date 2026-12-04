from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from agents.schemas import AgentResearchRequest


class SECResearchStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    CLARIFICATION_REQUIRED = "clarification_required"

    BLOCKED = "blocked"

    FAILED = "failed"


class SECResearchRequest(AgentResearchRequest):

    start_date: date | None = None

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
    )


class SECResearchSource(BaseModel):

    evidence_id: str

    ticker: str

    form: str

    filing_date: date

    section_name: str

    source_url: str

    chunk_id: str

    document_id: str

    text: str


class SECResearchTelemetry(BaseModel):

    total_latency_ms: float = 0

    total_sources: int = 0

    verified_claims: int = 0

    cutoff_violations: int = 0

    scope_violations: int = 0

    citation_violations: int = 0

    verification_performed: bool = False

    rag_telemetry: dict[str, Any] = Field(
        default_factory=dict
    )

    verification_telemetry: dict[str, Any] = Field(
        default_factory=dict
    )


class SECResearchResponse(BaseModel):

    request_id: str

    question: str

    tickers: list[str]

    as_of: date

    status: SECResearchStatus

    answer: str = ""

    claims: list[dict[str, Any]] = Field(
        default_factory=list
    )

    sources: list[SECResearchSource] = Field(
        default_factory=list
    )

    covered_companies: list[str] = Field(
        default_factory=list
    )

    missing_companies: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    telemetry: SECResearchTelemetry = Field(
        default_factory=SECResearchTelemetry
    )

    version: str = "1.0.0"
