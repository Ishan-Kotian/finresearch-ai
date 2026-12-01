import json

import pytest

from research.schemas import (
    ResearchEvidence,
    ResearchMode,
)

from research.retrieval_router import (
    RoutedRetrievalResponse,
)

from research.context_builder import (
    FinancialContextBuilder,
    hash_text,
    serialize_evidence,
    validate_evidence,
    prioritize_evidence,
    validate_context_integrity,
)


class FakeCounter:

    def count_tokens(self, text):

        return len(text)


def make_evidence(
    ticker="NVDA",
    rank=1,
    text="Revenue increased.",
):

    return ResearchEvidence(
        evidence_id=f"E{rank:03d}",
        chunk_id=f"chunk-{rank}",
        document_id=f"doc-{ticker}",
        ticker=ticker,
        form="10-K",
        filing_date="2025-02-01",
        section_name="Financial Results",
        source_url="https://www.sec.gov/example",
        text=text,
        retrieval_rank=rank,
        retrieval_score=0.03,
    )


def make_retrieval(
    evidence=None,
    tickers=None,
):

    evidence = (
        [make_evidence()]
        if evidence is None
        else evidence
    )

    return RoutedRetrievalResponse(
        question="Analyze NVIDIA revenue",
        mode=ResearchMode.FAST,
        tickers=tickers or ["NVDA"],
        requested_passages=5,
        total_results=len(evidence),
        results=evidence,
        total_latency_ms=100,
    )


@pytest.fixture
def builder():

    return FinancialContextBuilder(
        token_counter=FakeCounter()
    )


def test_hash_deterministic():

    assert hash_text("test") == hash_text("test")


def test_hash_changes():

    assert hash_text("a") != hash_text("b")


def test_serialization():

    data = json.loads(
        serialize_evidence(
            [make_evidence()]
        )
    )

    assert data[0]["evidence_id"] == "E001"

    assert data[0]["ticker"] == "NVDA"


def test_original_text_preserved():

    text = 'Revenue was "$10 billion".\nGrowth: 20%.'

    data = json.loads(
        serialize_evidence([
            make_evidence(text=text)
        ])
    )

    assert data[0]["passage"] == text


def test_duplicate_evidence_rejected():

    item = make_evidence()

    with pytest.raises(ValueError):

        validate_evidence(
            [item, item],
            ["NVDA"],
        )


def test_duplicate_chunk_rejected():

    first = make_evidence(rank=1)

    second = make_evidence(rank=2)

    second.chunk_id = first.chunk_id

    with pytest.raises(
        ValueError,
        match="Duplicate chunk",
    ):

        validate_evidence(
            [first, second],
            ["NVDA"],
        )


def test_unexpected_company():

    with pytest.raises(ValueError):

        validate_evidence(
            [make_evidence("AMD")],
            ["NVDA"],
        )


def test_empty_passage():

    with pytest.raises(ValueError):

        validate_evidence(
            [make_evidence(text="   ")],
            ["NVDA"],
        )


def test_company_prioritization():

    items = [
        make_evidence("NVDA", 1),
        make_evidence("NVDA", 2),
        make_evidence("AMD", 3),
    ]

    output = prioritize_evidence(
        items,
        ["NVDA", "AMD"],
    )

    assert [
        item.ticker
        for item in output
    ] == ["NVDA", "AMD", "NVDA"]


def test_basic_context(builder):

    context = builder.build(
        make_retrieval()
    )

    assert context.total_selected == 1

    assert not context.insufficient_context


def test_budget_respected(builder):

    context = builder.build(
        make_retrieval([
            make_evidence(
                rank=i,
                text="A" * 600,
            )
            for i in range(1, 6)
        ])
    )

    assert (
        context.context_tokens
        <= context.budget.available_evidence_tokens
    )

    assert context.excluded_evidence_ids


def test_oversized_passage(builder):

    context = builder.build(
        make_retrieval([
            make_evidence(text="A" * 5000)
        ])
    )

    assert context.total_selected == 0

    assert context.insufficient_context


def test_skip_large_passage(builder):

    context = builder.build(
        make_retrieval([
            make_evidence(
                rank=1,
                text="A" * 5000,
            ),
            make_evidence(rank=2),
        ])
    )

    assert context.total_selected == 1

    assert context.excluded_evidence_ids == [
        "E001"
    ]

    assert (
        context.selected_evidence[0]
        .evidence.evidence_id
        == "E002"
    )


def test_empty_retrieval(builder):

    context = builder.build(
        make_retrieval([])
    )

    assert context.total_selected == 0

    assert context.insufficient_context


def test_multi_company_context(builder):

    context = builder.build(
        make_retrieval(
            evidence=[
                make_evidence("NVDA", 1),
                make_evidence("AMD", 2),
            ],
            tickers=["NVDA", "AMD"],
        )
    )

    assert context.company_distribution == {
        "NVDA": 1,
        "AMD": 1,
    }


def test_missing_company(builder):

    context = builder.build(
        make_retrieval(
            evidence=[
                make_evidence("NVDA", 1)
            ],
            tickers=["NVDA", "AMD"],
        )
    )

    assert context.missing_companies == [
        "AMD"
    ]

    assert context.insufficient_context


def test_valid_integrity(builder):

    context = builder.build(
        make_retrieval()
    )

    assert validate_context_integrity(context)


def test_tampered_evidence(builder):

    context = builder.build(
        make_retrieval()
    )

    context.selected_evidence[
        0
    ].evidence.text = "Modified revenue"

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        validate_context_integrity(context)


def test_tampered_context(builder):

    context = builder.build(
        make_retrieval()
    )

    context.serialized_context = "modified"

    with pytest.raises(ValueError):

        validate_context_integrity(context)


def test_context_telemetry(builder):

    context = builder.build(
        make_retrieval()
    )

    assert context.latency_ms >= 0

    assert context.unused_evidence_tokens >= 0
