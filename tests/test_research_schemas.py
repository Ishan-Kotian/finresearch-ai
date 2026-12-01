import pytest

from pydantic import ValidationError

from research.schemas import (
    ResearchRequest,
    ResearchMode,
    ResearchIntent,
    ResearchEvidence,
    ResearchClaim,
    GeneratedResearchAnswer,
    ResearchTelemetry,
    ResearchResponse,
)


def test_default_research_mode():

    request = ResearchRequest(
        question="What drives NVIDIA revenue?"
    )

    assert request.mode == ResearchMode.FAST


def test_deep_research_mode():

    request = ResearchRequest(
        question="Analyze NVIDIA financial risks",
        mode="deep",
    )

    assert request.mode == ResearchMode.DEEP


def test_ticker_normalization():

    request = ResearchRequest(
        question="Compare financial performance",
        tickers=["nvda", " msft ", "NVDA"],
    )

    assert request.tickers == [
        "NVDA", "MSFT"
    ]


def test_unsupported_ticker():

    with pytest.raises(ValidationError):

        ResearchRequest(
            question="Analyze company revenue",
            tickers=["INVALID"],
        )


def test_empty_question():

    with pytest.raises(ValidationError):

        ResearchRequest(question="   ")


def test_invalid_top_k():

    with pytest.raises(ValidationError):

        ResearchRequest(
            question="Analyze revenue",
            top_k=100,
        )


def test_invalid_mode():

    with pytest.raises(ValidationError):

        ResearchRequest(
            question="Analyze revenue",
            mode="invalid",
        )


def test_invalid_date_range():

    with pytest.raises(ValidationError):

        ResearchRequest(
            question="Analyze revenue",
            start_date="2025-12-01",
            end_date="2024-01-01",
        )


def test_valid_claim():

    claim = ResearchClaim(
        claim="Revenue increased.",
        evidence_ids=["E001"],
    )

    assert claim.evidence_ids == ["E001"]


def test_duplicate_citations():

    with pytest.raises(ValidationError):

        ResearchClaim(
            claim="Revenue increased.",
            evidence_ids=["E001", "E001"],
        )


def test_invalid_citation():

    with pytest.raises(ValidationError):

        ResearchClaim(
            claim="Revenue increased.",
            evidence_ids=["INVALID"],
        )


def test_claim_without_citation():

    with pytest.raises(ValidationError):

        ResearchClaim(
            claim="Revenue increased.",
            evidence_ids=[],
        )


def test_insufficient_evidence_answer():

    answer = GeneratedResearchAnswer(
        answer="Insufficient evidence.",
        insufficient_evidence=True,
    )

    assert answer.insufficient_evidence


def test_supported_answer_requires_claims():

    with pytest.raises(ValidationError):

        GeneratedResearchAnswer(
            answer="Revenue increased."
        )


def test_negative_latency():

    with pytest.raises(ValidationError):

        ResearchTelemetry(
            total_latency_ms=-1
        )


def make_response(evidence_id="E001"):

    return ResearchResponse(
        request_id="test-request",
        question="Analyze NVIDIA revenue",
        tickers=["NVDA"],
        intent=ResearchIntent.REVENUE_ANALYSIS,
        mode=ResearchMode.FAST,
        answer=GeneratedResearchAnswer(
            answer="Revenue increased.",
            claims=[
                ResearchClaim(
                    claim="Revenue increased.",
                    evidence_ids=[evidence_id],
                )
            ],
        ),
        evidence=[
            ResearchEvidence(
                evidence_id="E001",
                chunk_id="chunk-1",
                document_id="doc-1",
                ticker="NVDA",
                form="10-K",
                filing_date="2025-01-01",
                section_name="Financial Results",
                source_url="https://www.sec.gov/",
                text="Revenue increased.",
                retrieval_rank=1,
            )
        ],
        telemetry=ResearchTelemetry(),
        model="qwen3:8b",
        prompt_version="1.0.0",
        created_at="2026-12-01T00:00:00Z",
    )


def test_valid_response():

    response = make_response()

    assert len(response.evidence) == 1


def test_unknown_evidence_reference():

    with pytest.raises(ValidationError):

        make_response("E999")
