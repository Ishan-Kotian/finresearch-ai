from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class RelevanceJudgmentV3(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    relevance: int = Field(
        ge=0,
        le=3,
    )

    explanation: str = Field(
        min_length=5,
        max_length=1500,
    )

    evidence_ids: list[str] = Field(
        max_length=5,
    )

    @model_validator(mode="after")
    def validate_evidence_selection(self):

        if not self.explanation.strip():

            raise ValueError(
                "Explanation cannot be blank"
            )

        if len(self.evidence_ids) != len(
            set(self.evidence_ids)
        ):

            raise ValueError(
                "Duplicate evidence IDs"
            )

        if (
            self.relevance == 0
            and self.evidence_ids
        ):

            raise ValueError(
                "Irrelevant passages cannot "
                "contain selected evidence"
            )

        if (
            self.relevance >= 2
            and not self.evidence_ids
        ):

            raise ValueError(
                "Relevant passages require evidence"
            )

        return self
