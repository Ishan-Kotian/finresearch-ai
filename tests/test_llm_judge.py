import json

from unittest.mock import Mock

import pytest

from evaluation.llm_judge import (
    FinancialLLMJudge,
    validate_judgment,
)

from llm.schemas import (
    RelevanceJudgment,
    LLMResponse,
)

from prompts.relevance_judge import (
    build_judge_messages,
)


PASSAGE = (
    "Research expenditure increased "
    "due to engineering costs."
)


def make_judgment(grade, quote):

    return RelevanceJudgment(
        relevance=grade,
        explanation="Financial evidence assessment.",
        evidence_quote=quote,
    )


def test_valid_relevant_judgment():

    judgment = make_judgment(
        3,
        "engineering costs",
    )

    assert validate_judgment(
        judgment,
        PASSAGE,
    )


def test_fabricated_quote():

    judgment = make_judgment(
        3,
        "Revenue increased by 30%",
    )

    with pytest.raises(
        ValueError,
        match="not verbatim",
    ):

        validate_judgment(
            judgment,
            PASSAGE,
        )


@pytest.mark.parametrize(
    "grade",
    [2, 3],
)
def test_missing_relevant_quote(grade):

    judgment = make_judgment(
        grade,
        "",
    )

    with pytest.raises(ValueError):

        validate_judgment(
            judgment,
            PASSAGE,
        )


def test_valid_irrelevant_judgment():

    judgment = make_judgment(
        0,
        "",
    )

    assert validate_judgment(
        judgment,
        PASSAGE,
    )


def test_irrelevant_with_quote():

    judgment = make_judgment(
        0,
        "engineering costs",
    )

    with pytest.raises(ValueError):

        validate_judgment(
            judgment,
            PASSAGE,
        )


def test_prompt_structure():

    messages = build_judge_messages(
        question="What drives R&D costs?",
        passage=PASSAGE,
        ticker="AAPL",
        form="10-Q",
        filing_date="2026-01-30",
        section_name="management_discussion",
    )

    assert len(messages) == 2

    assert messages[0]["role"] == "system"

    assert messages[1]["role"] == "user"

    payload = json.loads(
        messages[1]["content"]
    )

    assert payload["evidence_passage"] == PASSAGE

    assert "rank" not in payload

    assert "similarity_score" not in payload


def test_empty_question():

    with pytest.raises(ValueError):

        build_judge_messages(
            question="",
            passage=PASSAGE,
            ticker="AAPL",
            form="10-Q",
            filing_date="2026-01-30",
            section_name="management_discussion",
        )


def test_empty_passage():

    with pytest.raises(ValueError):

        build_judge_messages(
            question="What drives R&D costs?",
            passage="",
            ticker="AAPL",
            form="10-Q",
            filing_date="2026-01-30",
            section_name="management_discussion",
        )


def test_judge_with_mock_client():

    client = Mock()

    judgment = make_judgment(
        3,
        "engineering costs",
    )

    telemetry = LLMResponse(
        model="qwen3:8b",
        content=judgment.model_dump_json(),
        prompt_tokens=100,
        completion_tokens=30,
        total_latency_ms=1000,
        tokens_per_second=25,
        done=True,
    )

    client.structured_chat.return_value = (
        judgment,
        telemetry,
    )

    judge = FinancialLLMJudge(
        client=client
    )

    record = {
        "query_id": "AAPL-001",
        "chunk_id": "test-chunk",
        "ticker": "AAPL",
        "split": "development",
        "query": "What drives R&D costs?",
        "text": PASSAGE,
        "form": "10-Q",
        "filing_date": "2026-01-30",
        "section_name": "management_discussion",
    }

    result = judge.judge(record)

    assert result.relevance == 3

    assert result.query_id == "AAPL-001"

    assert result.chunk_id == "test-chunk"

    assert result.prompt_tokens == 100

    assert len(result.prompt_sha256) == 64

    judge.close()

    client.close.assert_called_once()
