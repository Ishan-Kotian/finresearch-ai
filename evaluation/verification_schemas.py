from enum import Enum

from pydantic import BaseModel, Field


class HumanLabel(str, Enum):

    SUPPORTED = "supported"

    CONTRADICTED = "contradicted"

    INSUFFICIENT = "insufficient_evidence"


class VerificationExample(BaseModel):

    example_id: str

    group_id: str

    question: str

    claim: str

    evidence_id: str

    evidence_text: str

    ticker: str

    source_url: str

    split: str

    human_label: HumanLabel | None = None

    annotation_reason: str = ""

    annotator: str = ""


class VerificationMetrics(BaseModel):

    total_examples: int = Field(ge=0)

    true_positives: int = Field(ge=0)

    false_positives: int = Field(ge=0)

    true_negatives: int = Field(ge=0)

    false_negatives: int = Field(ge=0)

    accuracy: float | None = None

    precision: float | None = None

    recall: float | None = None

    f1: float | None = None

    false_acceptance_rate: float | None = None

    acceptance_rate: float | None = None
