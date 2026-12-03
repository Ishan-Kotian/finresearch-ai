import time

from collections import Counter

from verification.numeric_extractor import (
    extract_numeric_facts,
)

from verification.numeric_schemas import (
    NumericStatus,
    NumericMatch,
    NumericClaimResult,
    NumericVerificationReport,
)


NUMERIC_VERIFIER_VERSION = "1.0.0"


def facts_match(claim_fact, evidence_fact):

    if claim_fact.kind != evidence_fact.kind:

        return False

    if claim_fact.currency != evidence_fact.currency:

        return False

    return (
        claim_fact.value
        == evidence_fact.value
    )


class FinancialNumericVerifier:

    def verify_claim(
        self,
        claim,
        evidence_registry,
        extraction_cache=None,
    ):

        cache = (
            extraction_cache
            if extraction_cache is not None
            else {}
        )

        if not claim.claim.strip():

            raise ValueError(
                "Claim cannot be empty"
            )

        if not claim.evidence_ids:

            raise ValueError(
                "Claim must have citations"
            )

        evidence_facts = {}

        for evidence_id in dict.fromkeys(
            claim.evidence_ids
        ):

            if evidence_id not in evidence_registry:

                raise ValueError(
                    f"Unknown evidence: {evidence_id}"
                )

            evidence = evidence_registry[
                evidence_id
            ]

            text = (
                evidence
                if isinstance(evidence, str)
                else evidence.text
            )

            if evidence_id not in cache:

                cache[evidence_id] = (
                    extract_numeric_facts(text)
                )

            evidence_facts[evidence_id] = (
                cache[evidence_id]
            )

        claim_facts = extract_numeric_facts(
            claim.claim
        )

        if not claim_facts:

            return NumericClaimResult(
                claim=claim.claim,
                status=NumericStatus.NOT_APPLICABLE,
                total_facts=0,
                matched_facts=0,
                unmatched_facts=0,
                matches=[],
            )

        matches = []

        for claim_fact in claim_facts:

            matched_ids = []

            for evidence_id, facts in (
                evidence_facts.items()
            ):

                if any(
                    facts_match(
                        claim_fact,
                        evidence_fact,
                    )
                    for evidence_fact in facts
                ):

                    matched_ids.append(
                        evidence_id
                    )

            matches.append(
                NumericMatch(
                    claim_fact=claim_fact,
                    matched=bool(matched_ids),
                    evidence_ids=matched_ids,
                )
            )

        total = len(matches)

        matched = sum(
            item.matched
            for item in matches
        )

        if matched == total:

            status = NumericStatus.MATCHED

        elif matched == 0:

            status = NumericStatus.UNMATCHED

        else:

            status = NumericStatus.PARTIAL

        return NumericClaimResult(
            claim=claim.claim,
            status=status,
            total_facts=total,
            matched_facts=matched,
            unmatched_facts=total - matched,
            matches=matches,
        )

    def verify(
        self,
        claims,
        evidence_registry,
    ):

        started = time.perf_counter()

        cache = {}

        results = [
            self.verify_claim(
                claim,
                evidence_registry,
                extraction_cache=cache,
            )
            for claim in claims
        ]

        counts = Counter(
            result.status.value
            for result in results
        )

        total_facts = sum(
            result.total_facts
            for result in results
        )

        matched_facts = sum(
            result.matched_facts
            for result in results
        )

        return NumericVerificationReport(

            total_claims=len(results),

            matched_claims=counts["matched"],

            partial_claims=counts["partial"],

            unmatched_claims=counts["unmatched"],

            not_applicable_claims=counts[
                "not_applicable"
            ],

            total_facts=total_facts,

            matched_facts=matched_facts,

            numeric_match_rate=(
                matched_facts / total_facts
                if total_facts
                else None
            ),

            latency_ms=(
                time.perf_counter() - started
            ) * 1000,

            results=results,
        )
