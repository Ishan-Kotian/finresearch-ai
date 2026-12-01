import pytest

from research.token_budget import (
    FinancialTokenCounter,
    calculate_token_budget,
    validate_prompt_capacity,
)


class FakeTokenizer:

    def encode(
        self,
        text,
        add_special_tokens=False,
    ):

        return text.split()


def test_token_counter():

    counter = FinancialTokenCounter(
        tokenizer=FakeTokenizer()
    )

    assert counter.count_tokens(
        "NVIDIA revenue increased"
    ) == 3


def test_empty_text():

    counter = FinancialTokenCounter(
        tokenizer=FakeTokenizer()
    )

    assert counter.count_tokens("") == 0


def test_invalid_text():

    counter = FinancialTokenCounter(
        tokenizer=FakeTokenizer()
    )

    with pytest.raises(TypeError):

        counter.count_tokens(None)


def test_standard_budget():

    budget = calculate_token_budget(
        question_tokens=100,
        context_window=4096,
        prompt_reserve=768,
        output_reserve=768,
        safety_margin=256,
        evidence_limit=2000,
    )

    assert budget.available_evidence_tokens == 2000


def test_reduced_budget():

    budget = calculate_token_budget(
        question_tokens=100,
        context_window=2048,
        prompt_reserve=512,
        output_reserve=512,
        safety_margin=128,
        evidence_limit=2000,
    )

    assert budget.available_evidence_tokens == 796


def test_zero_evidence_budget():

    budget = calculate_token_budget(
        question_tokens=100,
        context_window=1000,
        prompt_reserve=300,
        output_reserve=500,
        safety_margin=100,
    )

    assert budget.available_evidence_tokens == 0


def test_context_overflow():

    with pytest.raises(ValueError):

        calculate_token_budget(
            question_tokens=5000
        )


def test_negative_budget():

    with pytest.raises(ValueError):

        calculate_token_budget(
            question_tokens=-1
        )


def test_non_integer_budget():

    with pytest.raises(TypeError):

        calculate_token_budget(
            question_tokens=10.5
        )


def test_prompt_capacity():

    remaining = validate_prompt_capacity(
        prompt_tokens=2000,
        context_window=4096,
        output_tokens=768,
        safety_margin=256,
    )

    assert remaining == 1072


def test_prompt_overflow():

    with pytest.raises(
        ValueError,
        match="Context overflow",
    ):

        validate_prompt_capacity(
            prompt_tokens=4000,
            context_window=4096,
            output_tokens=768,
        )


def test_exact_capacity():

    remaining = validate_prompt_capacity(
        prompt_tokens=3072,
        context_window=4096,
        output_tokens=768,
        safety_margin=256,
    )

    assert remaining == 0
