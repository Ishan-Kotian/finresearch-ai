import time

from collections import Counter

from pydantic import BaseModel, Field

from research.context_builder import (
    FinancialContext,
    FinancialContextBuilder,
)

from research.prompt_builder import (
    FinancialPrompt,
    FinancialPromptBuilder,
    validate_prompt_integrity,
)


ADAPTIVE_PROMPT_VERSION = "1.0.0"


class AdaptivePromptResult(BaseModel):

    context: FinancialContext

    prompt: FinancialPrompt

    attempts: int = Field(ge=1)

    removed_evidence_ids: list[str]

    latency_ms: float = Field(ge=0)

    version: str = ADAPTIVE_PROMPT_VERSION


def choose_evidence_to_remove(evidence):

    if not evidence:
        return None

    counts = Counter(
        item.ticker for item in evidence
    )

    redundant = [
        item for item in evidence
        if counts[item.ticker] > 1
    ]

    candidates = redundant or evidence

    return max(
        candidates,
        key=lambda item: item.retrieval_rank,
    )


class AdaptiveFinancialPromptBuilder:

    def __init__(
        self,
        context_builder=None,
        prompt_builder=None,
    ):

        self.context_builder = (
            context_builder
            if context_builder is not None
            else FinancialContextBuilder()
        )

        self.prompt_builder = (
            prompt_builder
            if prompt_builder is not None
            else FinancialPromptBuilder(
                token_counter=(
                    self.context_builder.token_counter
                )
            )
        )

    def build(self, plan, retrieval):

        start = time.perf_counter()

        context = self.context_builder.build(
            retrieval
        )

        initial_ids = [
            item.evidence_id
            for item in retrieval.results
        ]

        active = [
            item.evidence
            for item in context.selected_evidence
        ]

        removed = []

        attempts = 0

        while True:

            attempts += 1

            try:

                prompt = self.prompt_builder.build(
                    plan,
                    context,
                )

                validate_prompt_integrity(prompt)

                return AdaptivePromptResult(
                    context=context,
                    prompt=prompt,
                    attempts=attempts,
                    removed_evidence_ids=removed,
                    latency_ms=(
                        time.perf_counter() - start
                    ) * 1000,
                )

            except ValueError as exc:

                if "Context overflow" not in str(exc):
                    raise

                if not active:
                    raise ValueError(
                        "Base prompt exceeds model "
                        "context even without evidence"
                    ) from exc

            victim = choose_evidence_to_remove(
                active
            )

            removed.append(victim.evidence_id)

            active = [
                item for item in active
                if item.evidence_id != victim.evidence_id
            ]

            reduced = retrieval.model_copy(
                update={
                    "results": active,
                    "total_results": len(active),
                }
            )

            context = self.context_builder.build(
                reduced
            )

            selected_ids = {
                item.evidence.evidence_id
                for item in context.selected_evidence
            }

            context = context.model_copy(
                update={
                    "total_retrieved": len(initial_ids),
                    "excluded_evidence_ids": [
                        evidence_id
                        for evidence_id in initial_ids
                        if evidence_id not in selected_ids
                    ],
                    "warnings": context.warnings + [
                        f"Adaptive prompt fitting removed "
                        f"{len(removed)} passage(s)."
                    ],
                }
            )

            active = [
                item.evidence
                for item in context.selected_evidence
            ]
