from datetime import date

import pytest

from agents.sec_schemas import (
    SECResearchRequest,
)

from agents.nodes.sec_research import (
    SECResearchAgent,
)

from agents.tools.sec_guard import (
    is_sec_url,
    validate_sec_evidence,
)


CUTOFF = date(2026, 11, 4)


def make_source(**updates):

    source = {

        "evidence_id": "E001",

        "ticker": "NVDA",

        "form": "10-K",

        "filing_date": "2025-02-26",

        "section_name": "Risk Factors",

        "source_url": (
            "https://www.sec.gov/Archives/"
            "edgar/data/example.htm"
        ),

        "chunk_id": "chunk-1",

        "document_id": "doc-1",

        "text": (
            "Export restrictions may adversely "
            "affect our business."
        ),
    }

    source.update(updates)

    return source


def make_claim(**updates):

    claim = {

        "claim": (
            "Export restrictions may adversely "
            "affect NVIDIA's business."
        ),

        "evidence_ids": ["E001"],
    }

    claim.update(updates)

    return claim


def make_request(**updates):

    payload = {

        "question": "Analyze NVIDIA export control risks",

        "tickers": ["NVDA"],

        "as_of": CUTOFF,
    }

    payload.update(updates)

    return SECResearchRequest(**payload)


class FakeRAGEngine:

    def __init__(self, **updates):

        self.calls = []

        self.result = {

            "status": "partial",

            "claims": [make_claim()],

            "sources": [make_source()],

            "verification_performed": True,

            "limitations": [],

            "rag_telemetry": {},

            "verification_telemetry": {},
        }

        self.result.update(updates)

    def research(self, request):

        self.calls.append(request)

        return self.result


def audit(sources, claims):

    return validate_sec_evidence(

        sources=sources,

        claims=claims,

        tickers=["NVDA"],

        as_of=CUTOFF,
    )


def test_valid_evidence():

    result = audit(
        [make_source()],
        [make_claim()],
    )

    assert result["valid"]


def test_future_disclosure():

    result = audit(

        [make_source(
            filing_date="2027-01-01"
        )],

        [make_claim()],
    )

    assert not result["valid"]

    assert result["violations"]["cutoff"] == 1


def test_wrong_company():

    result = audit(

        [make_source(ticker="AAPL")],

        [make_claim()],
    )

    assert result["violations"]["scope"] == 1


def test_unknown_citation():

    result = audit(

        [make_source()],

        [make_claim(evidence_ids=["E999"])],
    )

    assert not result["valid"]


def test_missing_citation():

    result = audit(

        [make_source()],

        [make_claim(evidence_ids=[])],
    )

    assert not result["valid"]


def test_duplicate_evidence():

    result = audit(

        [make_source(), make_source()],

        [make_claim()],
    )

    assert not result["valid"]


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://sec.gov.example.com/Archives/test",
        "http://www.sec.gov/Archives/test",
        "https://www.sec.gov@evil.com/Archives/test",
        "https://evil.com@www.sec.gov/Archives/test",
    ],
)
def test_invalid_source_urls(url):

    assert not is_sec_url(url)


def test_valid_sec_url():

    assert is_sec_url(
        "https://www.sec.gov/Archives/test"
    )


def test_agent_research():

    engine = FakeRAGEngine()

    agent = SECResearchAgent(engine=engine)

    response = agent.research(make_request())

    assert response.status.value == "partial"

    assert len(response.claims) == 1

    assert len(response.sources) == 1


def test_cutoff_propagation():

    engine = FakeRAGEngine()

    SECResearchAgent(engine=engine).research(
        make_request()
    )

    assert engine.calls[0].end_date == CUTOFF


def test_start_date_propagation():

    engine = FakeRAGEngine()

    SECResearchAgent(engine=engine).research(

        make_request(
            start_date="2025-01-01"
        )
    )

    assert engine.calls[0].start_date == date(
        2025, 1, 1
    )


def test_missing_company():

    engine = FakeRAGEngine()

    response = SECResearchAgent(
        engine=engine
    ).research(

        make_request(

            question="Analyze corporate risks",

            tickers=[],
        )
    )

    assert response.status.value == (
        "clarification_required"
    )

    assert not engine.calls


def test_conflicting_company_scope():

    engine = FakeRAGEngine()

    response = SECResearchAgent(
        engine=engine
    ).research(

        make_request(
            question="Analyze Apple risks"
        )
    )

    assert response.status.value == (
        "clarification_required"
    )

    assert not engine.calls


def test_invalid_date_range():

    engine = FakeRAGEngine()

    response = SECResearchAgent(
        engine=engine
    ).research(

        make_request(
            start_date="2027-01-01"
        )
    )

    assert response.status.value == "blocked"

    assert not engine.calls


def test_agent_blocks_future_evidence():

    engine = FakeRAGEngine(

        sources=[

            make_source(
                filing_date="2027-01-01"
            )
        ]
    )

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert response.status.value == "blocked"

    assert not response.claims

    assert not response.sources


def test_unverified_response():

    engine = FakeRAGEngine(
        verification_performed=False
    )

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert response.status.value == (
        "insufficient_evidence"
    )

    assert not response.claims


def test_empty_claims():

    engine = FakeRAGEngine(claims=[])

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert response.status.value == (
        "insufficient_evidence"
    )


def test_missing_company_coverage():

    response = SECResearchAgent(

        engine=FakeRAGEngine()

    ).research(

        make_request(

            question="Compare NVIDIA and AMD risks",

            tickers=["NVDA", "AMD"],
        )
    )

    assert response.status.value == "partial"

    assert response.missing_companies == ["AMD"]


def test_engine_exception():

    class BrokenEngine:

        def research(self, request):

            raise RuntimeError("Engine unavailable")

    response = SECResearchAgent(

        engine=BrokenEngine()

    ).research(make_request())

    assert response.status.value == "failed"


def test_raw_answer_not_published():

    engine = FakeRAGEngine(

        answer="UNVERIFIED GENERATED NARRATIVE"
    )

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert (
        "UNVERIFIED GENERATED NARRATIVE"
        not in response.answer
    )


def test_uncited_sources_removed():

    engine = FakeRAGEngine(

        sources=[

            make_source(),

            make_source(
                evidence_id="E002",
                chunk_id="chunk-2",
            ),
        ]
    )

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert len(response.sources) == 1

    assert response.sources[0].evidence_id == "E001"


def test_failed_engine_status_not_published():

    engine = FakeRAGEngine(
        status="validation_failed"
    )

    response = SECResearchAgent(
        engine=engine
    ).research(make_request())

    assert response.status.value == "failed"

    assert not response.claims
