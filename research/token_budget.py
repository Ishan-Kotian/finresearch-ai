from threading import RLock

from pydantic import BaseModel, Field

from config.settings import (
    RESEARCH_TOKENIZER_NAME,
    RESEARCH_CONTEXT_WINDOW,
    RESEARCH_CONTEXT_TOKEN_BUDGET,
    RESEARCH_MAX_OUTPUT_TOKENS,
    RESEARCH_PROMPT_TOKEN_RESERVE,
    RESEARCH_CONTEXT_SAFETY_MARGIN,
)


class TokenBudget(BaseModel):

    context_window: int = Field(gt=0)

    question_tokens: int = Field(ge=0)

    prompt_reserved_tokens: int = Field(ge=0)

    output_reserved_tokens: int = Field(gt=0)

    safety_margin_tokens: int = Field(ge=0)

    available_evidence_tokens: int = Field(ge=0)

    estimated_total_reserved_tokens: int = Field(ge=0)


class FinancialTokenCounter:

    def __init__(
        self,
        model_name=RESEARCH_TOKENIZER_NAME,
        tokenizer=None,
    ):

        self.model_name = model_name

        self._tokenizer = tokenizer

        self._lock = RLock()

    def get_tokenizer(self):

        with self._lock:

            if self._tokenizer is None:

                # Loaded here so figure-only questions don't need it.
                from transformers import AutoTokenizer

                self._tokenizer = (
                    AutoTokenizer.from_pretrained(
                        self.model_name,
                        trust_remote_code=False,
                    )
                )

            return self._tokenizer

    def count_tokens(self, text: str) -> int:

        if not isinstance(text, str):

            raise TypeError(
                "Text must be a string"
            )

        if not text:

            return 0

        with self._lock:

            tokenizer = self.get_tokenizer()

            tokens = tokenizer.encode(
                text,
                add_special_tokens=False,
            )

        return len(tokens)

    def count_messages(
        self,
        messages: list[dict],
    ) -> int:

        with self._lock:

            tokenizer = self.get_tokenizer()

            tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        return len(tokens)


def calculate_token_budget(
    question_tokens: int,
    context_window: int = RESEARCH_CONTEXT_WINDOW,
    prompt_reserve: int = RESEARCH_PROMPT_TOKEN_RESERVE,
    output_reserve: int = RESEARCH_MAX_OUTPUT_TOKENS,
    safety_margin: int = RESEARCH_CONTEXT_SAFETY_MARGIN,
    evidence_limit: int = RESEARCH_CONTEXT_TOKEN_BUDGET,
) -> TokenBudget:

    values = [
        question_tokens,
        context_window,
        prompt_reserve,
        output_reserve,
        safety_margin,
        evidence_limit,
    ]

    if any(
        type(value) is not int
        for value in values
    ):

        raise TypeError(
            "Token budgets must be integers"
        )

    if any(value < 0 for value in values):

        raise ValueError(
            "Token budgets cannot be negative"
        )

    if context_window == 0 or output_reserve == 0:

        raise ValueError(
            "Context window and output reserve "
            "must be positive"
        )

    reserved = (
        question_tokens
        + prompt_reserve
        + output_reserve
        + safety_margin
    )

    if reserved > context_window:

        raise ValueError(
            "Reserved tokens exceed context window"
        )

    available = min(
        context_window - reserved,
        evidence_limit,
    )

    return TokenBudget(
        context_window=context_window,
        question_tokens=question_tokens,
        prompt_reserved_tokens=prompt_reserve,
        output_reserved_tokens=output_reserve,
        safety_margin_tokens=safety_margin,
        available_evidence_tokens=available,
        estimated_total_reserved_tokens=reserved,
    )


def validate_prompt_capacity(
    prompt_tokens: int,
    context_window: int = RESEARCH_CONTEXT_WINDOW,
    output_tokens: int = RESEARCH_MAX_OUTPUT_TOKENS,
    safety_margin: int = RESEARCH_CONTEXT_SAFETY_MARGIN,
) -> int:

    values = [
        prompt_tokens,
        context_window,
        output_tokens,
        safety_margin,
    ]

    if any(
        type(value) is not int
        or value < 0
        for value in values
    ):

        raise ValueError(
            "Invalid token capacity values"
        )

    if context_window == 0 or output_tokens == 0:

        raise ValueError(
            "Context window and output tokens "
            "must be positive"
        )

    required = (
        prompt_tokens
        + output_tokens
        + safety_margin
    )

    if required > context_window:

        raise ValueError(
            f"Context overflow: {required} "
            f"required, {context_window} available"
        )

    return context_window - required
