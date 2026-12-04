from typing import Literal
from pydantic import BaseModel, Field

from research.schemas import ResearchEvidence
from research.rag_engine import ValidatedClaim, RAGTelemetry


class VerificationTelemetry(BaseModel):

    total_claims: int = 0
    accepted_claims: int = 0
    rejected_claims: int = 0
    withheld_claims: int = 0

    acceptance_rate: float | None = None

    generation_latency_ms: float = 0
    verification_latency_ms: float = 0
    semantic_latency_ms: float = 0
    numeric_latency_ms: float = 0
    total_latency_ms: float = 0

    original_citations: int = 0
    retained_citations: int = 0
    pruned_citations: int = 0

    verification_failed: bool = False


class VerifiedResearchResponse(BaseModel):

    question: str

    status: Literal[
        "success",
        "partial",
        "insufficient_evidence",
        "clarification_required",
        "unsupported",
        "validation_failed",
        "generation_failed",
        "verification_failed",
    ]

    answer: str

    tickers: list[str] = Field(default_factory=list)
    claims: list[ValidatedClaim] = Field(default_factory=list)
    sources: list[ResearchEvidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    covered_companies: list[str] = Field(default_factory=list)
    missing_companies: list[str] = Field(default_factory=list)

    insufficient_evidence: bool = False
    verification_performed: bool = False

    model: str | None = None
    verification_model: str | None = None

    prompt_sha256: str | None = None
    context_sha256: str | None = None

    rag_telemetry: RAGTelemetry = Field(
        default_factory=RAGTelemetry
    )

    verification_telemetry: VerificationTelemetry = Field(
        default_factory=VerificationTelemetry
    )

    engine_version: str = "1.1.0"
