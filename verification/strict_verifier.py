import time

from collections import Counter
from types import SimpleNamespace

from verification.combined_schemas import (
    ClaimDecision,
)

from verification.fact_alignment import (
    FinancialFactAlignmentEngine,
)

from verification.fact_schemas import (
    FactAlignmentStatus,
)

from research.entities import extract_tickers


class StrictFinancialVerifier:

    def __init__(
        self,
        combined_verifier,
        fact_engine=None,
    ):

        self.combined_verifier = combined_verifier

        self.fact_engine = (
            fact_engine
            if fact_engine is not None
            else FinancialFactAlignmentEngine()
        )

    def verify(self, claims, evidence_registry):

        started = time.perf_counter()

        claims = list(claims)

        report = self.combined_verifier.verify(
            claims,
            evidence_registry,
        ).model_copy(deep=True)

        if report.verification_failed:
            return report

        try:

            if len(claims) != len(report.results):

                raise ValueError(
                    "Verification result count mismatch"
                )

            for claim, result in zip(
                claims,
                report.results,
            ):

                if claim.claim != result.claim:

                    raise ValueError(
                        "Claim alignment mismatch"
                    )

                if result.decision != ClaimDecision.ACCEPTED:
                    continue

                tickers = extract_tickers(
                    claim.claim
                )

                retained_ids = []

                for evidence_id in (
                    result.accepted_evidence_ids
                ):

                    if evidence_id not in claim.evidence_ids:

                        raise ValueError(
                            "Unexpected evidence identifier"
                        )

                    source = evidence_registry[
                        evidence_id
                    ]

                    source_ticker = getattr(
                        source,
                        "ticker",
                        None,
                    )

                    if len(tickers) > 1:
                        continue

                    if tickers and source_ticker != tickers[0]:
                        continue

                    company = (
                        tickers[0]
                        if tickers else None
                    )

                    single_claim = SimpleNamespace(
                        claim=claim.claim,
                        evidence_ids=[evidence_id],
                    )

                    alignment = self.fact_engine.verify_claim(
                        single_claim,
                        evidence_registry,
                        company=company,
                    )

                    if alignment.status in {
                        FactAlignmentStatus.MATCHED,
                        FactAlignmentStatus.NOT_APPLICABLE,
                    }:

                        retained_ids.append(
                            evidence_id
                        )

                result.accepted_evidence_ids = (
                    retained_ids
                )

                if not retained_ids:

                    result.decision = (
                        ClaimDecision.WITHHELD
                    )

                    result.reasons.append(
                        "Structured financial fact alignment "
                        "could not be established."
                    )

                else:

                    result.reasons.append(
                        "Passed structured financial "
                        "fact screening."
                    )

        except Exception:

            report.verification_failed = True

            for result in report.results:

                result.decision = ClaimDecision.WITHHELD

                result.accepted_evidence_ids = []

                result.reasons.append(
                    "Strict verification failed closed."
                )

        counts = Counter(
            result.decision.value
            for result in report.results
        )

        report.accepted_claims = counts["accepted"]

        report.rejected_claims = counts["rejected"]

        report.withheld_claims = counts["withheld"]

        report.acceptance_rate = (
            report.accepted_claims / report.total_claims
            if report.total_claims else None
        )

        report.total_latency_ms = (
            time.perf_counter() - started
        ) * 1000

        report.version = "1.1.0-strict"

        return report
