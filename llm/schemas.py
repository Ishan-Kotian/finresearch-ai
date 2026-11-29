
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class LLMMessage(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    role: Literal[
        "system",
        "user",
        "assistant",
    ]

    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value):

        if not value.strip():
            raise ValueError(
                "Message content cannot be blank"
            )

        return value


class LLMResponse(BaseModel):

    model: str

    content: str

    prompt_tokens: int = Field(
        default=0, ge=0
    )

    completion_tokens: int = Field(
        default=0, ge=0
    )

    total_latency_ms: float = Field(
        default=0, ge=0
    )

    load_latency_ms: float = Field(
        default=0, ge=0
    )

    prompt_latency_ms: float = Field(
        default=0, ge=0
    )

    generation_latency_ms: float = Field(
        default=0, ge=0
    )

    tokens_per_second: float = Field(
        default=0, ge=0
    )

    prompt_tokens_per_second: float = Field(
        default=0, ge=0
    )

    thinking_present: bool = False

    done: bool = False

    done_reason: str | None = None

    retry_count: int = Field(
        default=0, ge=0
    )


class RelevanceJudgment(BaseModel):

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

    evidence_quote: str = Field(
        max_length=1500,
    )

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, value):

        if len(value.strip()) < 5:
            raise ValueError(
                "Explanation is too short"
            )

        return value.strip()
