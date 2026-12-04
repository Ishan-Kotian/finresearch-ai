from verification.financial_metrics import check_metric_alignment

import logging
import time

from collections import Counter
from types import SimpleNamespace

from verification.schemas import VerificationStatus

from verification.numeric_schemas import NumericStatus

from verification.numeric_verifier import (
    FinancialNumericVerifier,
)

from verification.combined_schemas import (
    ClaimDecision,
    CombinedClaimResult,
    CombinedVerificationReport,
)


logger = logging.getLogger(__name__)


COMBINED_VERIFIER_VERSION = "1.0.0"


def decide_claim(semantic_status, numeric_status):

    if semantic_status in {
        VerificationStatus.CONTRADICTED,
        VerificationStatus.UNSUPPORTED,
    }:

        return ClaimDecision.REJECTED

    if semantic_status != VerificationStatus.SUPPORTED:

        return ClaimDecision.WITHHELD

    if numeric_status in {
        NumericStatus.MATCHED,
        NumericStatus.NOT_APPLICABLE,
    }:

        return ClaimDecision.ACCEPTED

    return ClaimDecision.WITHHELD


class CombinedFinancialVerifier:

    def __init__(
        self,
        semantic_verifier,
        numeric_verifier=None,
    ):

        self.semantic_verifier = semantic_verifier

        self.numeric_verifier = (
            numeric_verifier
            if numeric_verifier is not None
            else FinancialNumericVerifier()
        )

    def verify(self, claims, evidence_registry):

        started = time.perf_counter()

        claims = list(claims)

        semantic_latency = 0.0

        numeric_latency = 0.0

        model_name = getattr(
            getattr(
                self.semantic_verifier,
                "engine",
                None,
            ),
            "model_name",
            "unknown",
        )

        results = []

        verification_failed = False

        try:

            semantic_report = (
                self.semantic_verifier.verify(
                    claims,
                    evidence_registry,
                )
            )

            semantic_latency = (
                semantic_report.latency_ms
            )

            if len(semantic_report.results) != len(claims):

                raise RuntimeError(
                    "Semantic result count mismatch"
                )

            for claim, semantic in zip(
                claims,
                semantic_report.results,
            ):

                if semantic.claim != claim.claim:

                    raise RuntimeError(
                        "Claim alignment mismatch"
                    )

                if set(semantic.evidence_ids) != set(
                    claim.evidence_ids
                ):

                    raise RuntimeError(
                        "Citation alignment mismatch"
                    )

                numeric_started = time.perf_counter()

                numeric = (
                    self.numeric_verifier.verify_claim(
                        claim,
                        evidence_registry,
                    )
                )

                accepted_ids = []

                reasons = []

                decision = decide_claim(
                    semantic.status,
                    numeric.status,
                )

                if decision == ClaimDecision.ACCEPTED:

                    for evidence_id in dict.fromkeys(
                        semantic.supporting_evidence_ids
                    ):

                        if evidence_id not in claim.evidence_ids:

                            raise RuntimeError(
                                "Unexpected supporting citation"
                            )

                        evidence = evidence_registry[evidence_id]

                        evidence_text = (
                            evidence
                            if isinstance(evidence, str)
                            else evidence.text
                        )

                        alignment = check_metric_alignment(
                            claim.claim,
                            evidence_text,
                        )

                        if not alignment["aligned"]:

                            reasons.append(
                                f"{evidence_id}: Missing financial "
                                f"metrics: {alignment['missing_metrics']}"
                            )

                            continue

                        single_claim = SimpleNamespace(
                            claim=claim.claim,
                            evidence_ids=[evidence_id],
                        )

                        single_result = (
                            self.numeric_verifier.verify_claim(
                                single_claim,
                                evidence_registry,
                            )
                        )

                        if single_result.status in {
                            NumericStatus.MATCHED,
                            NumericStatus.NOT_APPLICABLE,
                        }:

                            accepted_ids.append(
                                evidence_id
                            )

                    if not accepted_ids:

                        decision = ClaimDecision.WITHHELD

                        reasons.append(
                            "No individual supporting passage "
                            "contains all recognized numerical facts."
                        )

                if decision == ClaimDecision.ACCEPTED:

                    reasons.append(
                        "Passed semantic and numerical screening."
                    )

                elif decision == ClaimDecision.REJECTED:

                    reasons.append(
                        "Semantic evidence does not support "
                        "the claim or contradicts it."
                    )

                else:

                    reasons.append(
                        "Evidence is insufficient, conflicting "
                        "or numerically inconsistent."
                    )

                numeric_latency += (
                    time.perf_counter() - numeric_started
                ) * 1000

                results.append(
                    CombinedClaimResult(
                        claim=claim.claim,
                        original_evidence_ids=claim.evidence_ids,
                        accepted_evidence_ids=accepted_ids,
                        semantic_status=semantic.status,
                        numeric_status=numeric.status,
                        decision=decision,
                        reasons=reasons,
                    )
                )

        except Exception:

            logger.exception(
                "Combined financial verification failed"
            )

            verification_failed = True

            # Fail closed: discard any earlier acceptances.

            results = [
                CombinedClaimResult(
                    claim=claim.claim,
                    original_evidence_ids=claim.evidence_ids,
                    decision=ClaimDecision.WITHHELD,
                    reasons=[
                        "Verification could not be completed."
                    ],
                )
                for claim in claims
            ]

        counts = Counter(
            result.decision.value
            for result in results
        )

        total = len(results)

        return CombinedVerificationReport(

            total_claims=total,

            accepted_claims=counts["accepted"],

            rejected_claims=counts["rejected"],

            withheld_claims=counts["withheld"],

            acceptance_rate=(
                counts["accepted"] / total
                if total else None
            ),

            semantic_latency_ms=semantic_latency,

            numeric_latency_ms=numeric_latency,

            total_latency_ms=(
                time.perf_counter() - started
            ) * 1000,

            verification_failed=verification_failed,

            model_name=model_name,

            version=COMBINED_VERIFIER_VERSION,

            results=results,
        )
