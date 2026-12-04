from pydantic import BaseModel, Field

from verification.schemas import (
    NLIPrediction,
    VerificationStatus,
)


class WindowPrediction(BaseModel):

    window_id: str

    evidence_id: str

    text: str

    start: int

    end: int

    prediction: NLIPrediction


class WindowVerificationResult(BaseModel):

    claim: str

    evidence_id: str

    full_passage_prediction: NLIPrediction

    window_predictions: list[WindowPrediction] = Field(
        default_factory=list
    )

    best_window: WindowPrediction | None = None

    status: VerificationStatus

    entailment_improvement: float = 0.0

    total_windows: int = 0

    truncated_windows: int = 0

    latency_ms: float = 0.0

    version: str = "1.0.0"
