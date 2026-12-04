from enum import Enum

from pydantic import BaseModel, Field

from verification.schemas import VerificationStatus
from verification.numeric_schemas import NumericStatus


class ClaimDecision(str, Enum):

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    WITHHELD = "withheld"


class CombinedClaimResult(BaseModel):

    claim: str

    original_evidence_ids: list[str]

    accepted_evidence_ids: list[str] = Field(
        default_factory=list
    )

    semantic_status: VerificationStatus | None = None

    numeric_status: NumericStatus | None = None

    decision: ClaimDecision

    reasons: list[str] = Field(default_factory=list)


class CombinedVerificationReport(BaseModel):

    total_claims: int

    accepted_claims: int

    rejected_claims: int

    withheld_claims: int

    acceptance_rate: float | None

    semantic_latency_ms: float = 0

    numeric_latency_ms: float = 0

    total_latency_ms: float = 0

    verification_failed: bool = False

    model_name: str

    version: str = "1.0.0"

    results: list[CombinedClaimResult]
