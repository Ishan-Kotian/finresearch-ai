from types import SimpleNamespace

import pytest

from research.rag_engine import (
    validate_claim_references,
    render_claims,
    resolve_sources,
    FinancialRAGEngine,
)

from research.schemas import ResearchRequest


def generated(
    text="Reported revenue increased.",
    ids=None,
    insufficient=False,
):

    return SimpleNamespace(
        claims=[
            SimpleNamespace(
                claim=text,
                evidence_ids=(
                    ["E001"]
                    if ids is None
                    else ids
                ),
            )
        ],
        insufficient_evidence=insufficient,
    )


def test_valid_citation():

    claims = validate_claim_references(
        generated(),
        ["E001"],
    )

    assert len(claims) == 1


def test_multiple_citations():

    claims = validate_claim_references(
        generated(ids=["E001", "E002"]),
        ["E001", "E002"],
    )

    assert len(claims[0].evidence_ids) == 2


def test_unknown_citation():

    with pytest.raises(
        ValueError,
        match="Unknown evidence",
    ):

        validate_claim_references(
            generated(ids=["E999"]),
            ["E001"],
        )


def test_missing_citation():

    with pytest.raises(
        ValueError,
        match="no citations",
    ):

        validate_claim_references(
            generated(ids=[]),
            ["E001"],
        )


def test_duplicate_citation():

    with pytest.raises(
        ValueError,
        match="Duplicate citations",
    ):

        validate_claim_references(
            generated(ids=["E001", "E001"]),
            ["E001"],
        )


def test_empty_claim():

    with pytest.raises(
        ValueError,
        match="Empty claim",
    ):

        validate_claim_references(
            generated(text=" "),
            ["E001"],
        )


def test_empty_claims_allowed():

    result = SimpleNamespace(
        claims=[],
        insufficient_evidence=True,
    )

    assert validate_claim_references(
        result,
        ["E001"],
    ) == []


def test_empty_claims_rejected():

    result = SimpleNamespace(
        claims=[],
        insufficient_evidence=False,
    )

    with pytest.raises(ValueError):

        validate_claim_references(
            result,
            ["E001"],
        )


def test_claim_rendering():

    claims = validate_claim_references(
        generated(),
        ["E001"],
    )

    assert render_claims(claims) == (
        "Reported revenue increased. [E001]"
    )


def test_empty_rendering():

    assert "insufficient" in render_claims([])


def test_source_resolution():

    claims = validate_claim_references(
        generated(),
        ["E001"],
    )

    context = SimpleNamespace(
        selected_evidence=[
            SimpleNamespace(
                evidence=SimpleNamespace(
                    evidence_id="E001"
                )
            ),
            SimpleNamespace(
                evidence=SimpleNamespace(
                    evidence_id="E002"
                )
            ),
        ]
    )

    sources = resolve_sources(
        claims,
        context,
    )

    assert len(sources) == 1

    assert sources[0].evidence_id == "E001"


def test_unresolved_source():

    claims = validate_claim_references(
        generated(),
        ["E001"],
    )

    context = SimpleNamespace(
        selected_evidence=[]
    )

    with pytest.raises(ValueError):

        resolve_sources(
            claims,
            context,
        )


class FakeUnderstanding:

    def __init__(self, clarification=False):

        self.clarification = clarification

    def understand(self, request):

        return SimpleNamespace(
            tickers=["NVDA"],
            requires_clarification=self.clarification,
            clarification_reason="Specify a company.",
        )


class EmptyRouter:

    def retrieve(self, plan):

        return SimpleNamespace(
            results=[],
            warnings=["No matching evidence"],
        )


class UnsupportedRouter:

    def retrieve(self, plan):

        raise NotImplementedError(
            "Market data is not connected."
        )


class ForbiddenCall:

    def __getattr__(self, name):

        raise AssertionError(
            f"Unexpected call: {name}"
        )


def test_clarification_skips_inference():

    engine = FinancialRAGEngine(
        understanding=FakeUnderstanding(
            clarification=True
        ),
        router=ForbiddenCall(),
        adaptive_builder=ForbiddenCall(),
        client=ForbiddenCall(),
    )

    result = engine.research(
        ResearchRequest(
            question="Analyze revenue"
        )
    )

    assert result.status == (
        "clarification_required"
    )

    assert result.telemetry.llm_calls == 0


def test_empty_retrieval_skips_inference():

    engine = FinancialRAGEngine(
        understanding=FakeUnderstanding(),
        router=EmptyRouter(),
        adaptive_builder=ForbiddenCall(),
        client=ForbiddenCall(),
    )

    result = engine.research(
        ResearchRequest(
            question="Analyze NVIDIA revenue"
        )
    )

    assert result.status == (
        "insufficient_evidence"
    )

    assert result.telemetry.llm_calls == 0


def test_unsupported_query():

    engine = FinancialRAGEngine(
        understanding=FakeUnderstanding(),
        router=UnsupportedRouter(),
        adaptive_builder=ForbiddenCall(),
        client=ForbiddenCall(),
    )

    result = engine.research(
        ResearchRequest(
            question="Analyze NVIDIA stock price"
        )
    )

    assert result.status == "unsupported"

    assert result.telemetry.llm_calls == 0
