from unittest.mock import Mock

import pytest

from llm.schemas import (
    RelevanceJudgment,
    LLMResponse,
)

from evaluation.judge_recovery import (
    judge_with_recovery,
    build_correction_messages,
    JudgmentRecoveryError,
)


PASSAGE = (
    "Capital expenditure increased due to "
    "i nvestment in technical infrastructure, "
    "including servers and data centers."
)


MESSAGES = [
    {
        "role": "system",
        "content": "Evaluate financial evidence.",
    },
    {
        "role": "user",
        "content": PASSAGE,
    },
]


def make_response(quote, grade=3):

    judgment = RelevanceJudgment(
        relevance=grade,
        explanation="The passage provides financial evidence.",
        evidence_quote=quote,
    )

    telemetry = LLMResponse(
        model="qwen3:8b",
        content=judgment.model_dump_json(),
        prompt_tokens=100,
        completion_tokens=50,
        total_latency_ms=1000,
        done=True,
    )

    return judgment, telemetry


def test_valid_first_attempt():

    client = Mock()

    client.structured_chat.return_value = (
        make_response("servers and data centers")
    )

    result = judge_with_recovery(
        client,
        MESSAGES,
        PASSAGE,
    )

    assert result.attempts == 1

    assert result.recovered is False

    assert result.corrective_retries == 0

    client.structured_chat.assert_called_once()


def test_recovery_after_invalid_quote():

    client = Mock()

    client.structured_chat.side_effect = [
        make_response(
            "investment in technical infrastructure"
        ),
        make_response(
            "i nvestment in technical infrastructure"
        ),
    ]

    result = judge_with_recovery(
        client,
        MESSAGES,
        PASSAGE,
    )

    assert result.attempts == 2

    assert result.recovered is True

    assert result.corrective_retries == 1

    assert result.total_prompt_tokens == 200

    assert result.total_completion_tokens == 100

    assert (
        result.judgment.evidence_quote
        in PASSAGE
    )


def test_recovery_exhausted():

    client = Mock()

    client.structured_chat.return_value = (
        make_response("fabricated quotation")
    )

    with pytest.raises(
        JudgmentRecoveryError
    ) as error:

        judge_with_recovery(
            client,
            MESSAGES,
            PASSAGE,
            max_retries=2,
        )

    assert client.structured_chat.call_count == 3

    assert len(error.value.diagnostics) == 3


def test_correction_preserves_original_messages():

    judgment, _ = make_response(
        "invalid quote"
    )

    corrected = build_correction_messages(
        MESSAGES,
        judgment,
        "Evidence quote is not verbatim",
    )

    assert corrected[:2] == MESSAGES

    assert len(MESSAGES) == 2

    assert corrected[2]["role"] == "assistant"

    assert corrected[3]["role"] == "user"

    assert (
        "Evidence quote is not verbatim"
        in corrected[3]["content"]
    )


def test_zero_retries():

    client = Mock()

    client.structured_chat.return_value = (
        make_response("invalid quote")
    )

    with pytest.raises(JudgmentRecoveryError):

        judge_with_recovery(
            client,
            MESSAGES,
            PASSAGE,
            max_retries=0,
        )

    assert client.structured_chat.call_count == 1


def test_negative_retries():

    with pytest.raises(ValueError):

        judge_with_recovery(
            Mock(),
            MESSAGES,
            PASSAGE,
            max_retries=-1,
        )


def test_irrelevant_judgment():

    client = Mock()

    client.structured_chat.return_value = (
        make_response("", grade=0)
    )

    result = judge_with_recovery(
        client,
        MESSAGES,
        PASSAGE,
    )

    assert result.judgment.relevance == 0

    assert result.attempts == 1


def test_missing_quote_recovery():

    client = Mock()

    client.structured_chat.side_effect = [
        make_response("", grade=2),
        make_response(
            "servers and data centers",
            grade=2,
        ),
    ]

    result = judge_with_recovery(
        client,
        MESSAGES,
        PASSAGE,
    )

    assert result.recovered is True

    assert result.judgment.relevance == 2
