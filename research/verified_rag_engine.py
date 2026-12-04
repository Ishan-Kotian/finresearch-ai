import logging
import time

from research.schemas import ResearchRequest

from research.rag_engine import (
    FinancialRAGEngine,
    ValidatedClaim,
    render_claims,
)

from research.verified_schemas import (
    VerifiedResearchResponse,
    VerificationTelemetry,
)

from verification.combined_schemas import ClaimDecision
from verification.combined_verifier import CombinedFinancialVerifier
from verification.claim_verifier import FinancialClaimVerifier
from verification.nli_engine import FinancialNLIEngine
from verification.financial_nli_adapter import FinancialNLIAdapter
from verification.strict_verifier import StrictFinancialVerifier


logger = logging.getLogger(__name__)


def build_evidence_registry(sources):

    registry = {}

    for source in sources:

        if source.evidence_id in registry:
            raise ValueError("Duplicate evidence identifier")

        registry[source.evidence_id] = source

    return registry


def select_accepted_claims(original_claims, report, registry):

    if report.verification_failed:
        raise RuntimeError("Verification report failed")

    if len(original_claims) != len(report.results):
        raise ValueError("Verification result count mismatch")

    accepted = []

    for original, result in zip(original_claims, report.results):

        if original.claim != result.claim:
            raise ValueError("Claim alignment mismatch")

        if set(original.evidence_ids) != set(
            result.original_evidence_ids
        ):
            raise ValueError("Original citation mismatch")

        if result.decision != ClaimDecision.ACCEPTED:
            continue

        ids = list(dict.fromkeys(result.accepted_evidence_ids))

        if not ids:
            raise ValueError("Accepted claim has no citations")

        if not set(ids).issubset(original.evidence_ids):
            raise ValueError("Unexpected citation introduced")

        if any(eid not in registry for eid in ids):
            raise ValueError("Unknown evidence identifier")

        accepted.append(
            ValidatedClaim(
                claim=original.claim,
                evidence_ids=ids,
            )
        )

    return accepted


def prune_sources(claims, registry):

    ids = list(dict.fromkeys(
        eid
        for claim in claims
        for eid in claim.evidence_ids
    ))

    return [registry[eid] for eid in ids]


def calculate_company_coverage(tickers, sources):

    available = {source.ticker for source in sources}

    covered = [
        ticker for ticker in tickers
        if ticker in available
    ]

    missing = [
        ticker for ticker in tickers
        if ticker not in available
    ]

    return covered, missing


class VerifiedFinancialRAGEngine:

    def __init__(
        self,
        rag_engine=None,
        verifier=None,
        nli_device="cpu",
    ):

        self.rag_engine = (
            rag_engine
            if rag_engine is not None
            else FinancialRAGEngine()
        )

        self.owns_rag_engine = rag_engine is None

        self.verifier = verifier
        self.nli_device = nli_device

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):

        if self.owns_rag_engine:
            self.rag_engine.close()

    def get_verifier(self):

        if self.verifier is None:

            nli = FinancialNLIEngine(
                device=self.nli_device
            )

            adapter = FinancialNLIAdapter(nli)

            semantic = FinancialClaimVerifier(adapter)

            combined = CombinedFinancialVerifier(semantic)

            self.verifier = StrictFinancialVerifier(combined)

        return self.verifier

    def research(self, request: ResearchRequest):

        started = time.perf_counter()

        telemetry = VerificationTelemetry()

        original = None

        def finish(
            status,
            answer,
            claims=None,
            sources=None,
            limitations=None,
            performed=False,
            verification_model=None,
        ):

            claims = claims or []
            sources = sources or []

            tickers = (
                original.tickers
                if original is not None
                else request.tickers
            )

            covered, missing = calculate_company_coverage(
                tickers, sources
            )

            telemetry.retained_citations = len(sources)

            telemetry.pruned_citations = max(
                0,
                telemetry.original_citations - len(sources),
            )

            telemetry.total_latency_ms = (
                time.perf_counter() - started
            ) * 1000

            return VerifiedResearchResponse(
                question=request.question,
                status=status,
                answer=answer,
                tickers=tickers,
                claims=claims,
                sources=sources,
                limitations=limitations or [],
                covered_companies=covered,
                missing_companies=missing,
                insufficient_evidence=status != "success",
                verification_performed=performed,
                verification_model=verification_model,
                model=original.model if original else None,
                prompt_sha256=(
                    original.prompt_sha256 if original else None
                ),
                context_sha256=(
                    original.context_sha256 if original else None
                ),
                rag_telemetry=(
                    original.telemetry
                    if original
                    else RAGTelemetry()
                ),
                verification_telemetry=telemetry,
            )

        generation_started = time.perf_counter()

        try:

            original = self.rag_engine.research(request)

        except Exception:

            logger.exception("Financial generation failed")

            telemetry.generation_latency_ms = (
                time.perf_counter() - generation_started
            ) * 1000

            return finish(
                "generation_failed",
                "Financial research could not be completed.",
            )

        telemetry.generation_latency_ms = (
            time.perf_counter() - generation_started
        ) * 1000

        telemetry.total_claims = len(original.claims)

        telemetry.original_citations = len(original.sources)

        if original.status not in {"success", "partial"}:

            messages = {
                "clarification_required":
                    "Please clarify the research question.",
                "unsupported":
                    "This research request is not supported.",
                "insufficient_evidence":
                    "Insufficient financial evidence.",
                "generation_failed":
                    "Financial answer generation failed.",
                "validation_failed":
                    "Generated claims failed validation.",
            }

            return finish(
                original.status,
                messages.get(
                    original.status,
                    "Research could not be completed.",
                ),
            )

        if not original.claims:

            return finish(
                "insufficient_evidence",
                "No claims available for verification.",
            )

        verification_started = time.perf_counter()

        try:

            registry = build_evidence_registry(original.sources)

            report = self.get_verifier().verify(
                original.claims,
                registry,
            )

            accepted = select_accepted_claims(
                original.claims,
                report,
                registry,
            )

            sources = prune_sources(accepted, registry)

            telemetry.accepted_claims = len(accepted)

            telemetry.rejected_claims = report.rejected_claims

            telemetry.withheld_claims = report.withheld_claims

            if (
                telemetry.accepted_claims
                + telemetry.rejected_claims
                + telemetry.withheld_claims
                != telemetry.total_claims
            ):
                raise ValueError("Invalid verification counts")

            telemetry.acceptance_rate = (
                len(accepted) / len(original.claims)
            )

            telemetry.semantic_latency_ms = (
                report.semantic_latency_ms
            )

            telemetry.numeric_latency_ms = (
                report.numeric_latency_ms
            )

            telemetry.verification_latency_ms = (
                time.perf_counter() - verification_started
            ) * 1000

            if not accepted:

                return finish(
                    "insufficient_evidence",
                    "No generated claims passed verification.",
                    performed=True,
                    verification_model=report.model_name,
                )

            covered, missing = calculate_company_coverage(
                original.tickers,
                sources,
            )

            limitations = []

            removed = len(original.claims) - len(accepted)

            if removed:

                limitations.append(
                    f"{removed} claim(s) did not pass verification."
                )

            if missing:

                limitations.append(
                    "Missing screened company coverage: "
                    + ", ".join(missing)
                )

            if original.limitations:

                limitations.append(
                    "The original research reported additional limitations."
                )

            partial = bool(
                removed
                or missing
                or original.insufficient_evidence
                or original.limitations
                or original.status == "partial"
            )

            return finish(
                status="partial" if partial else "success",
                answer=render_claims(accepted),
                claims=accepted,
                sources=sources,
                limitations=limitations,
                performed=True,
                verification_model=report.model_name,
            )

        except Exception:

            logger.exception("Financial verification failed")

            telemetry.verification_failed = True

            telemetry.accepted_claims = 0
            telemetry.rejected_claims = 0
            telemetry.withheld_claims = len(original.claims)

            telemetry.acceptance_rate = 0.0

            telemetry.verification_latency_ms = (
                time.perf_counter() - verification_started
            ) * 1000

            return finish(
                "verification_failed",
                "Verification failed. No generated claims were released.",
                limitations=["Verification failed closed."],
            )
