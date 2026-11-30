from unittest.mock import Mock

import pytest

from llm.schemas import (
    RelevanceJudgment,
    LLMResponse,
)

from evaluation.llm_judge_v2 import (
    FinancialLLMJudgeV2,
    hash_text,
    hash_messages,
    JUDGE_VERSION,
)


def make_record():

    return {
        "query_id": "GOOGL-TEST",
        "chunk_id": "chunk-test",
        "ticker": "GOOGL",
        "split": "development",
        "query": (
            "What infrastructure investments "
            "does Alphabet disclose?"
        ),
        "text": (
            "Alphabet increased its i nvestment "
            "in servers and data centers."
        ),
        "form": "10-K",
        "filing_date": "2025-02-05",
        "section_name": "management_discussion",
        "source_url": "https://www.sec.gov/",
    }


def make_client(quote, grade=2):

    client = Mock()

    client.get_model_info.return_value = {
        "name": "qwen3:8b",
        "digest": "test-model-digest",
    }

    judgment = RelevanceJudgment(
        relevance=grade,
        explanation=(
            "The passage provides financial evidence."
        ),
        evidence_quote=quote,
    )

    telemetry = LLMResponse(
        model="qwen3:8b",
        content=judgment.model_dump_json(),
        prompt_tokens=500,
        completion_tokens=80,
        total_latency_ms=2000,
        tokens_per_second=25,
        retry_count=0,
        done=True,
    )

    client.structured_chat.return_value = (
        judgment,
        telemetry,
    )

    return client


def test_exact_grounding():

    client = make_client(
        "servers and data centers"
    )

    judge = FinancialLLMJudgeV2(client)

    result = judge.judge(make_record())

    assert result.grounding_method == "exact"

    assert result.grounding_corrected is False


def test_split_word_grounding():

    client = make_client(
        "investment in servers and data centers"
    )

    judge = FinancialLLMJudgeV2(client)

    result = judge.judge(make_record())

    assert result.grounding_corrected is True

    assert result.evidence_quote == (
        "i nvestment in servers and data centers"
    )

    assert result.original_evidence_quote == (
        "investment in servers and data centers"
    )


def test_source_offsets():

    client = make_client(
        "servers and data centers"
    )

    record = make_record()

    result = FinancialLLMJudgeV2(
        client
    ).judge(record)

    assert record["text"][
        result.source_start_offset:
        result.source_end_offset
    ] == result.evidence_quote


def test_fabricated_quote_rejected():

    client = make_client(
        "Revenue increased by 50%"
    )

    with pytest.raises(ValueError):

        FinancialLLMJudgeV2(
            client
        ).judge(make_record())


def test_missing_relevant_quote():

    client = make_client("", grade=2)

    with pytest.raises(ValueError):

        FinancialLLMJudgeV2(
            client
        ).judge(make_record())


def test_irrelevant_empty_quote():

    client = make_client("", grade=0)

    result = FinancialLLMJudgeV2(
        client
    ).judge(make_record())

    assert result.relevance == 0

    assert result.evidence_quote == ""

    assert result.grounding_method == "empty"


def test_irrelevant_nonempty_quote():

    client = make_client(
        "servers and data centers",
        grade=0,
    )

    with pytest.raises(ValueError):

        FinancialLLMJudgeV2(
            client
        ).judge(make_record())


def test_model_digest_required():

    client = make_client(
        "servers and data centers"
    )

    client.get_model_info.return_value = {}

    with pytest.raises(ValueError):

        FinancialLLMJudgeV2(client)


def test_provenance():

    client = make_client(
        "servers and data centers"
    )

    result = FinancialLLMJudgeV2(
        client
    ).judge(make_record())

    assert result.judge_version == JUDGE_VERSION

    assert result.model_digest == (
        "test-model-digest"
    )

    assert len(result.prompt_sha256) == 64

    assert len(result.input_sha256) == 64

    assert len(result.passage_sha256) == 64


def test_telemetry():

    client = make_client(
        "servers and data centers"
    )

    result = FinancialLLMJudgeV2(
        client
    ).judge(make_record())

    assert result.prompt_tokens == 500

    assert result.completion_tokens == 80

    assert result.inference_latency_ms == 2000

    assert result.grounding_latency_ms >= 0


def test_missing_required_field():

    record = make_record()

    del record["source_url"]

    client = make_client(
        "servers and data centers"
    )

    with pytest.raises(ValueError):

        FinancialLLMJudgeV2(
            client
        ).judge(record)


def test_hash_deterministic():

    assert hash_text("financial") == (
        hash_text("financial")
    )


def test_hash_changes():

    assert hash_text("revenue") != (
        hash_text("profit")
    )


def test_message_hash_deterministic():

    first = [
        {
            "role": "user",
            "content": "Financial research",
        }
    ]

    second = [
        {
            "content": "Financial research",
            "role": "user",
        }
    ]

    assert hash_messages(first) == (
        hash_messages(second)
    )


def test_external_client_not_closed():

    client = make_client(
        "servers and data centers"
    )

    with FinancialLLMJudgeV2(client):
        pass

    client.close.assert_not_called()


def test_single_inference_call():

    client = make_client(
        "investment in servers and data centers"
    )

    FinancialLLMJudgeV2(
        client
    ).judge(make_record())

    client.structured_chat.assert_called_once()
