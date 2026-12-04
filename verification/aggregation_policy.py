from pydantic import BaseModel, Field

from verification.schemas import (
    EvidenceVerification,
    VerificationStatus,
)


AGGREGATION_POLICY_VERSION = "2.0.0"


class AggregationDecision(BaseModel):

    status: VerificationStatus

    supporting_evidence_ids: list[str] = Field(
        default_factory=list
    )

    contradicting_evidence_ids: list[str] = Field(
        default_factory=list
    )

    uncertain_evidence_ids: list[str] = Field(
        default_factory=list
    )

    neutral_evidence_ids: list[str] = Field(
        default_factory=list
    )

    truncated_evidence_ids: list[str] = Field(
        default_factory=list
    )

    version: str = AGGREGATION_POLICY_VERSION


def aggregate_evidence(
    evidence_results: list[EvidenceVerification],
    entailment_threshold: float = 0.8,
    contradiction_threshold: float = 0.8,
    neutral_threshold: float = 0.8,
) -> AggregationDecision:

    thresholds = [
        entailment_threshold,
        contradiction_threshold,
        neutral_threshold,
    ]

    if any(not 0.5 < value <= 1 for value in thresholds):
        raise ValueError("Invalid verification threshold")

    supporting = []
    contradicting = []
    uncertain = []
    neutral = []
    truncated = []

    for result in evidence_results:

        prediction = result.prediction
        evidence_id = result.evidence_id

        if prediction.truncated:

            truncated.append(evidence_id)

        elif prediction.entailment >= entailment_threshold:

            supporting.append(evidence_id)

        elif prediction.contradiction >= contradiction_threshold:

            contradicting.append(evidence_id)

        elif prediction.neutral >= neutral_threshold:

            neutral.append(evidence_id)

        else:

            uncertain.append(evidence_id)

    if supporting and contradicting:

        status = VerificationStatus.CONFLICTING

    elif contradicting:

        status = VerificationStatus.CONTRADICTED

    elif truncated:

        status = VerificationStatus.UNCERTAIN

    elif supporting:

        status = VerificationStatus.SUPPORTED

    elif uncertain:

        status = VerificationStatus.UNCERTAIN

    elif neutral:

        status = VerificationStatus.UNSUPPORTED

    else:

        status = VerificationStatus.UNCERTAIN

    return AggregationDecision(

        status=status,

        supporting_evidence_ids=supporting,

        contradicting_evidence_ids=contradicting,

        uncertain_evidence_ids=uncertain,

        neutral_evidence_ids=neutral,

        truncated_evidence_ids=truncated,
    )
