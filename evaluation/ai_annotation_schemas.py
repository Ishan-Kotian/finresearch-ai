from pydantic import BaseModel, Field, ConfigDict

from evaluation.verification_schemas import HumanLabel


class AIAnnotation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    label: HumanLabel

    reason: str = Field(
        min_length=10,
        max_length=1500,
    )

    evidence_quote: str = Field(
        default="",
        max_length=2000,
    )

    confidence: float = Field(
        ge=0,
        le=1,
    )
