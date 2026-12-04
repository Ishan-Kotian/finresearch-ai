import pytest

from research.schemas import ResearchRequest, ResearchEvidence

from research.rag_engine import (
    FinancialRAGResponse,
    ValidatedClaim,
)

from research.verified_rag_engine import (
    VerifiedFinancialRAGEngine,
    build_evidence_registry,
)

from verification.combined_schemas import (
    ClaimDecision,
    CombinedClaimResult,
    CombinedVerificationReport,
)


def source(eid="E001", ticker="NVDA"):

    return ResearchEvidence(
        evidence_id=eid,
        chunk_id=f"chunk-{eid}",
        document_id="document-1",
        ticker=ticker,
        form="10-K",
        filing_date="2025-02-26",
        section_name="Financial results",
        source_url="https://www.sec.gov/",
        text="Revenue was $5 billion.",
        retrieval_rank=1,
    )


def claim():

    return ValidatedClaim(
        claim="Revenue was $5 billion.",
        evidence_ids=["E001"],
    )


class FakeRAG:

    def __init__(self, status="success", tickers=None):

        self.status = status
        self.tickers = tickers or ["NVDA"]

    def research(self, request):

        return FinancialRAGResponse(
            question=request.question,
            status=self.status,
            answer="UNSCREENED ANSWER",
            tickers=self.tickers,
            claims=[claim()],
            sources=[source()],
        )


class FakeVerifier:

    def __init__(
        self,
        decision="accepted",
        failed=False,
        ids=None,
    ):

        self.decision = decision
        self.failed = failed
        self.ids = ids
        self.calls = 0

    def verify(self, claims, registry):

        self.calls += 1

        accepted = int(self.decision == "accepted")
        rejected = int(self.decision == "rejected")
        withheld = int(self.decision == "withheld")

        ids = (
            self.ids
            if self.ids is not None
            else ["E001"] if accepted else []
        )

        return CombinedVerificationReport(
            total_claims=1,
            accepted_claims=accepted,
            rejected_claims=rejected,
            withheld_claims=withheld,
            acceptance_rate=float(accepted),
            verification_failed=self.failed,
            model_name="mock-nli",
            results=[
                CombinedClaimResult(
                    claim=claims[0].claim,
                    original_evidence_ids=claims[0].evidence_ids,
                    accepted_evidence_ids=ids,
                    decision=ClaimDecision(self.decision),
                )
            ],
        )


def run(verifier, rag=None):

    engine = VerifiedFinancialRAGEngine(
        rag_engine=rag or FakeRAG(),
        verifier=verifier,
    )

    return engine.research(
        ResearchRequest(
            question="Analyze NVIDIA revenue."
        )
    )


def test_accepted_claim():

    response = run(FakeVerifier())

    assert response.status == "success"
    assert len(response.claims) == 1
    assert len(response.sources) == 1


def test_original_answer_not_released():

    response = run(FakeVerifier())

    assert "UNSCREENED" not in response.answer


@pytest.mark.parametrize(
    "decision",
    ["rejected", "withheld"],
)
def test_blocked_claim(decision):

    response = run(FakeVerifier(decision))

    assert response.status == "insufficient_evidence"
    assert response.claims == []
    assert response.sources == []


def test_failed_report():

    response = run(FakeVerifier(failed=True))

    assert response.status == "verification_failed"
    assert response.claims == []


def test_unknown_citation():

    response = run(FakeVerifier(ids=["E999"]))

    assert response.status == "verification_failed"


def test_missing_citation():

    response = run(FakeVerifier(ids=[]))

    assert response.status == "verification_failed"


def test_missing_company():

    response = run(
        FakeVerifier(),
        FakeRAG(tickers=["NVDA", "AMD"]),
    )

    assert response.status == "partial"
    assert response.missing_companies == ["AMD"]


def test_duplicate_evidence():

    with pytest.raises(ValueError):

        build_evidence_registry([
            source(),
            source(),
        ])


@pytest.mark.parametrize(
    "status",
    [
        "unsupported",
        "clarification_required",
        "generation_failed",
        "validation_failed",
        "insufficient_evidence",
    ],
)
def test_skip_verification(status):

    verifier = FakeVerifier()

    response = run(
        verifier,
        FakeRAG(status=status),
    )

    assert response.status == status
    assert verifier.calls == 0
    assert response.claims == []


def test_verifier_exception():

    class BrokenVerifier:

        def verify(self, claims, registry):

            raise RuntimeError("Unavailable")

    response = run(BrokenVerifier())

    assert response.status == "verification_failed"
    assert response.claims == []
    assert response.sources == []


def test_telemetry():

    response = run(FakeVerifier())

    telemetry = response.verification_telemetry

    assert telemetry.total_claims == 1
    assert telemetry.accepted_claims == 1
    assert telemetry.acceptance_rate == 1.0
