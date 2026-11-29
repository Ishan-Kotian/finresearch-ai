import json
import time

from pydantic import BaseModel, Field

from llm.schemas import RelevanceJudgment

from evaluation.llm_judge import (
    validate_judgment,
)


RECOVERY_VERSION = "1.0.0"

MAX_CORRECTIVE_RETRIES = 2


class RecoveryResult(BaseModel):

    judgment: RelevanceJudgment

    attempts: int = Field(ge=1)

    corrective_retries: int = Field(ge=0)

    recovered: bool

    total_latency_ms: float = Field(ge=0)

    total_prompt_tokens: int = Field(ge=0)

    total_completion_tokens: int = Field(ge=0)

    validation_errors: list[str] = Field(
        default_factory=list
    )


class JudgmentRecoveryError(ValueError):

    def __init__(self, message, diagnostics):

        super().__init__(message)

        self.diagnostics = diagnostics


def build_correction_messages(
    original_messages,
    rejected_judgment,
    validation_error,
):

    feedback = {
        "validation_error": validation_error,
        "instruction": (
            "Re-evaluate the original question and passage. "
            "Return a valid structured judgment. "
            "The evidence quote must be one contiguous "
            "substring copied exactly from the original passage. "
            "Preserve spelling, whitespace and punctuation. "
            "Do not combine separate sentences or bullet points. "
            "Prefer a short quotation of 5 to 20 words "
            "that directly supports the relevance grade. "
            "Do not correct document extraction artifacts. "
            "For grade 0, return an empty quotation. "
            "Do not change the relevance grade merely "
            "to bypass evidence validation."
        ),
    }

    return [
        *original_messages,
        {
            "role": "assistant",
            "content": rejected_judgment.model_dump_json(),
        },
        {
            "role": "user",
            "content": json.dumps(
                feedback,
                ensure_ascii=False,
            ),
        },
    ]


def judge_with_recovery(
    client,
    messages,
    passage,
    max_retries=MAX_CORRECTIVE_RETRIES,
):

    if max_retries < 0:

        raise ValueError(
            "max_retries must be non-negative"
        )

    start = time.perf_counter()

    current_messages = list(messages)

    validation_errors = []

    diagnostics = []

    total_prompt_tokens = 0

    total_completion_tokens = 0

    for attempt in range(max_retries + 1):

        judgment, telemetry = client.structured_chat(
            messages=current_messages,
            schema=RelevanceJudgment,
            temperature=0.0,
            max_tokens=512,
        )

        total_prompt_tokens += telemetry.prompt_tokens

        total_completion_tokens += (
            telemetry.completion_tokens
        )

        try:

            validate_judgment(
                judgment,
                passage,
            )

            return RecoveryResult(
                judgment=judgment,
                attempts=attempt + 1,
                corrective_retries=attempt,
                recovered=attempt > 0,
                total_latency_ms=(
                    time.perf_counter() - start
                ) * 1000,
                total_prompt_tokens=total_prompt_tokens,
                total_completion_tokens=total_completion_tokens,
                validation_errors=validation_errors,
            )

        except ValueError as error:

            validation_errors.append(str(error))

            diagnostics.append({
                "attempt": attempt + 1,
                "error": str(error),
                "rejected_judgment": (
                    judgment.model_dump()
                ),
            })

            if attempt == max_retries:

                raise JudgmentRecoveryError(
                    "Evidence validation failed "
                    "after corrective retries",
                    diagnostics,
                ) from error

            current_messages = (
                build_correction_messages(
                    original_messages=messages,
                    rejected_judgment=judgment,
                    validation_error=str(error),
                )
            )

    raise RuntimeError(
        "Unexpected recovery termination"
    )
