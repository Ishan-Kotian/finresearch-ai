from enum import Enum

from pydantic import BaseModel, Field


class NLILabel(str, Enum):

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class VerificationStatus(str, Enum):

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNCERTAIN = "uncertain"
    CONFLICTING = "conflicting"


class NLIPrediction(BaseModel):

    label: NLILabel

    entailment: float = Field(ge=0, le=1)

    neutral: float = Field(ge=0, le=1)

    contradiction: float = Field(ge=0, le=1)

    truncated: bool = False


class EvidenceVerification(BaseModel):

    evidence_id: str

    prediction: NLIPrediction


class ClaimVerification(BaseModel):

    claim: str

    evidence_ids: list[str]

    status: VerificationStatus

    supporting_evidence_ids: list[str] = Field(
        default_factory=list
    )

    contradicting_evidence_ids: list[str] = Field(
        default_factory=list
    )

    evidence_results: list[EvidenceVerification] = Field(
        default_factory=list
    )


class VerificationReport(BaseModel):

    total_claims: int

    supported_claims: int

    unsupported_claims: int

    contradicted_claims: int

    uncertain_claims: int

    conflicting_claims: int

    support_rate: float = Field(ge=0, le=1)

    total_evidence_pairs: int

    truncated_pairs: int

    latency_ms: float = Field(ge=0)

    model_name: str

    version: str

    results: list[ClaimVerification]
