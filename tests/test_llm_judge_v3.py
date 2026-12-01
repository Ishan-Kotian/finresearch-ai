import pytest

from unittest.mock import MagicMock

from pydantic import ValidationError

from llm.schemas import LLMResponse

from llm.judge_v3_schemas import (
    RelevanceJudgmentV3,
)

from evaluation.llm_judge_v3 import (
    FinancialLLMJudgeV3,
    hash_text,
    hash_messages,
)


def make_record():

    return {
        "query_id": "AAPL-001",
        "chunk_id": "chunk-001",
        "ticker": "AAPL",
        "split": "development",
        "query": "What drives revenue growth?",
        "text": (
            "Revenue increased by 15%. "
            "Growth was driven by demand. "
            "Expenses increased."
        ),
        "form": "10-K",
        "filing_date": "2025-11-01",
        "section_name": "Management Discussion",
        "source_url": "https://www.sec.gov/",
    }


def make_client(
    grade=3,
    evidence_ids=None,
):

    if evidence_ids is None:

        evidence_ids = ["S002"]

    client = MagicMock()

    client.get_model_info.return_value = {
        "name": "qwen3:8b",
        "digest": "test-model-digest",
    }

    judgment = RelevanceJudgmentV3(
        relevance=grade,
        explanation="Financial evidence.",
        evidence_ids=evidence_ids,
    )

    telemetry = LLMResponse(
        model="qwen3:8b",
        content=judgment.model_dump_json(),
        prompt_tokens=800,
        completion_tokens=60,
        total_latency_ms=4000,
        tokens_per_second=25,
        done=True,
        done_reason="stop",
    )

    client.structured_chat.return_value = (
        judgment,
        telemetry,
    )

    return client


def test_valid_schema():

    result = RelevanceJudgmentV3(
        relevance=3,
        explanation="Direct evidence.",
        evidence_ids=["S001"],
    )

    assert result.relevance == 3


def test_invalid_grade():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=4,
            explanation="Invalid grade.",
            evidence_ids=[],
        )


def test_string_grade_rejected():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance="3",
            explanation="Invalid grade.",
            evidence_ids=["S001"],
        )


def test_relevant_without_evidence():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=2,
            explanation="Missing evidence.",
            evidence_ids=[],
        )


def test_irrelevant_with_evidence():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=0,
            explanation="Irrelevant evidence.",
            evidence_ids=["S001"],
        )


def test_duplicate_ids():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=3,
            explanation="Duplicate evidence.",
            evidence_ids=["S001", "S001"],
        )


def test_too_many_ids():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=3,
            explanation="Excess evidence.",
            evidence_ids=[
                f"S{i:03d}"
                for i in range(6)
            ],
        )


def test_extra_field_rejected():

    with pytest.raises(ValidationError):

        RelevanceJudgmentV3(
            relevance=3,
            explanation="Direct evidence.",
            evidence_ids=["S001"],
            evidence_quote="Not permitted",
        )


def test_exact_source_extraction():

    judge = FinancialLLMJudgeV3(
        client=make_client()
    )

    result = judge.judge(
        make_record()
    )

    assert result.evidence[0].text == (
        "Growth was driven by demand."
    )


def test_source_offsets():

    record = make_record()

    judge = FinancialLLMJudgeV3(
        client=make_client()
    )

    result = judge.judge(record)

    for span in result.evidence:

        assert span.text == record["text"][
            span.start_offset:
            span.end_offset
        ]


def test_multiple_spans():

    judge = FinancialLLMJudgeV3(
        client=make_client(
            evidence_ids=["S003", "S001"]
        )
    )

    result = judge.judge(
        make_record()
    )

    assert result.evidence_ids == [
        "S001",
        "S003",
    ]


def test_unknown_span_rejected():

    judge = FinancialLLMJudgeV3(
        client=make_client(
            evidence_ids=["S999"]
        )
    )

    with pytest.raises(ValueError):

        judge.judge(make_record())


def test_grade_zero():

    judge = FinancialLLMJudgeV3(
        client=make_client(
            grade=0,
            evidence_ids=[],
        )
    )

    result = judge.judge(
        make_record()
    )

    assert result.evidence == []


def test_grade_one_without_evidence():

    judge = FinancialLLMJudgeV3(
        client=make_client(
            grade=1,
            evidence_ids=[],
        )
    )

    result = judge.judge(
        make_record()
    )

    assert result.relevance == 1


def test_provenance():

    record = make_record()

    judge = FinancialLLMJudgeV3(
        client=make_client()
    )

    result = judge.judge(record)

    assert result.passage_sha256 == (
        hash_text(record["text"])
    )

    assert result.model_digest == (
        "test-model-digest"
    )

    assert result.judge_version == "3.0.0"

    assert len(result.registry_sha256) == 64

    assert len(result.input_sha256) == 64


def test_telemetry():

    judge = FinancialLLMJudgeV3(
        client=make_client()
    )

    result = judge.judge(
        make_record()
    )

    assert result.prompt_tokens == 800

    assert result.completion_tokens == 60

    assert result.inference_latency_ms == 4000


def test_missing_field():

    record = make_record()

    del record["source_url"]

    judge = FinancialLLMJudgeV3(
        client=make_client()
    )

    with pytest.raises(ValueError):

        judge.judge(record)


def test_model_digest_required():

    client = make_client()

    client.get_model_info.return_value = {}

    with pytest.raises(ValueError):

        FinancialLLMJudgeV3(
            client=client
        )


def test_model_change_rejected():

    client = make_client()

    judge = FinancialLLMJudgeV3(
        client=client
    )

    client.get_model_info.return_value = {
        "digest": "different-model"
    }

    with pytest.raises(RuntimeError):

        judge.judge(make_record())

    client.structured_chat.assert_not_called()


def test_single_inference():

    client = make_client()

    judge = FinancialLLMJudgeV3(
        client=client
    )

    judge.judge(make_record())

    client.structured_chat.assert_called_once()


def test_external_client_not_closed():

    client = make_client()

    with FinancialLLMJudgeV3(
        client=client
    ):

        pass

    client.close.assert_not_called()


def test_message_hash_deterministic():

    messages = [
        {
            "role": "user",
            "content": "Financial research",
        }
    ]

    assert hash_messages(messages) == (
        hash_messages(messages)
    )


def test_repeated_evidence_unambiguous():

    record = make_record()

    record["text"] = (
        "Revenue increased.\n"
        "Revenue increased."
    )

    judge = FinancialLLMJudgeV3(
        client=make_client(
            evidence_ids=["S002"]
        )
    )

    result = judge.judge(record)

    assert result.evidence[0].start_offset > 0
