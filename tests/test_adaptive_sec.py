import pytest

from agents.nodes.adaptive_sec import (
    AdaptiveSECResearchAgent,
)

from agents.sec_schemas import (
    SECResearchRequest,
    SECResearchResponse,
    SECResearchSource,
    SECResearchTelemetry,
)

from agents.sec_aggregation import (
    aggregate_sec_results,
)


def make_request(**updates):

    payload = {

        "question": "What risks does NVIDIA disclose?",

        "tickers": ["NVDA"],

        "as_of": "2026-11-04",
    }

    payload.update(updates)

    return SECResearchRequest(**payload)


def make_result(
    ticker="NVDA",
    status="partial",
    filing_date="2025-02-26",
):

    accepted = status == "partial"

    return SECResearchResponse(

        request_id="test",

        question="Research risks",

        tickers=[ticker],

        as_of="2026-11-04",

        status=status,

        claims=[{

            "claim": f"{ticker} faces competition.",

            "evidence_ids": ["E001"],

        }] if accepted else [],

        sources=[

            SECResearchSource(

                evidence_id="E001",

                ticker=ticker,

                form="10-K",

                filing_date=filing_date,

                section_name="Risk Factors",

                source_url=(
                    "https://www.sec.gov/Archives/test"
                ),

                chunk_id=f"{ticker}-chunk",

                document_id=f"{ticker}-document",

                text="We face competition.",
            )

        ] if accepted else [],

        telemetry=SECResearchTelemetry(

            verification_performed=True,
        ),
    )


class FakeAgent:

    def __init__(self, results):

        self.results = iter(results)

        self.calls = []

    def research(self, request):

        self.calls.append(request)

        return next(self.results)


def test_fast_success_no_retry():

    engine = FakeAgent([make_result()])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert len(engine.calls) == 1

    assert result.status.value == "partial"


def test_deep_recovery():

    engine = FakeAgent([

        make_result(
            status="insufficient_evidence"
        ),

        make_result(),
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert len(engine.calls) == 2

    assert engine.calls[1].mode == "deep"

    assert result.adaptive_telemetry.recovered_companies == 1


def test_retry_limit():

    engine = FakeAgent([

        make_result(
            status="insufficient_evidence"
        ),

        make_result(
            status="insufficient_evidence"
        ),
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert len(engine.calls) == 2

    assert not result.claims


def test_blocked_request_no_retry():

    engine = FakeAgent([

        make_result(status="blocked")
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert len(engine.calls) == 1

    assert result.status.value == "blocked"


def test_cutoff_preserved():

    engine = FakeAgent([

        make_result(
            status="insufficient_evidence"
        ),

        make_result(),
    ])

    request = make_request()

    AdaptiveSECResearchAgent(
        engine
    ).research(request)

    assert all(

        call.as_of == request.as_of

        for call in engine.calls
    )


def test_citation_collision():

    claims, sources = aggregate_sec_results([

        make_result("NVDA"),

        make_result("AMD"),
    ])

    assert len(sources) == 2

    assert len({
        source.evidence_id
        for source in sources
    }) == 2

    assert claims[0]["evidence_ids"] != (
        claims[1]["evidence_ids"]
    )


def test_duplicate_claim_removal():

    result = make_result()

    claims, sources = aggregate_sec_results([
        result,
        result,
    ])

    assert len(claims) == 1

    assert len(sources) == 1


def test_company_decomposition():

    engine = FakeAgent([

        make_result("AMD"),

        make_result("NVDA"),
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(

        make_request(

            question="Compare NVIDIA and AMD risks",

            tickers=["NVDA", "AMD"],
        )
    )

    assert len(engine.calls) == 2

    assert result.covered_companies == [
        "AMD",
        "NVDA",
    ]


def test_future_evidence_blocked():

    engine = FakeAgent([

        make_result(
            filing_date="2027-01-01"
        )
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert result.status.value == "blocked"

    assert not result.claims


def test_scope_violation_blocked():

    engine = FakeAgent([

        make_result("AAPL")
    ])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(make_request())

    assert result.status.value == "blocked"


def test_deep_mode_single_attempt():

    engine = FakeAgent([

        make_result(
            status="insufficient_evidence"
        )
    ])

    AdaptiveSECResearchAgent(
        engine
    ).research(

        make_request(mode="deep")
    )

    assert len(engine.calls) == 1

    assert engine.calls[0].mode == "deep"


def test_unverified_claims_not_aggregated():

    result = make_result()

    result.telemetry.verification_performed = False

    claims, sources = aggregate_sec_results([
        result
    ])

    assert not claims

    assert not sources


def test_unsupported_comparison():

    engine = FakeAgent([])

    result = AdaptiveSECResearchAgent(
        engine
    ).research(

        make_request(

            question="Compare NVIDIA and AMD investments",

            tickers=["NVDA", "AMD"],
        )
    )

    assert result.status.value == (
        "clarification_required"
    )

    assert not engine.calls


@pytest.mark.parametrize(
    "status",
    [
        "success",
        "partial",
        "blocked",
        "failed",
        "clarification_required",
        "insufficient_evidence",
    ],
)
def test_status_assignment_preserves_enum(status):

    from agents.adaptive_sec_schemas import (
        AdaptiveSECResponse,
    )

    response = AdaptiveSECResponse(
        request_id="assignment-test",
        question="Research NVIDIA risks",
        tickers=["NVDA"],
        as_of="2026-11-04",
        status="insufficient_evidence",
    )

    response.status = status

    assert response.status.value == status


def test_invalid_status_assignment_rejected():

    from pydantic import ValidationError

    from agents.adaptive_sec_schemas import (
        AdaptiveSECResponse,
    )

    response = AdaptiveSECResponse(
        request_id="assignment-test",
        question="Research NVIDIA risks",
        tickers=["NVDA"],
        as_of="2026-11-04",
        status="insufficient_evidence",
    )

    with pytest.raises(ValidationError):

        response.status = "invalid_status"
