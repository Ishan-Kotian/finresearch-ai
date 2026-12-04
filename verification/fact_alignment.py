import time

from verification.fact_extractor import (
    FinancialFactExtractor,
)

from verification.fact_schemas import (
    FactAlignmentStatus,
    FactAlignmentResult,
    FactMatch,
    GrowthDirection,
)


FACT_ALIGNMENT_VERSION = "1.0.0"


def facts_align(claim, evidence):

    if claim.metric != evidence.metric:
        return False

    if claim.value != evidence.value:
        return False

    if claim.numeric_kind != evidence.numeric_kind:
        return False

    if claim.currency != evidence.currency:
        return False

    if (
        claim.company is not None
        and claim.company != evidence.company
    ):
        return False

    if (
        claim.fiscal_year is not None
        and claim.fiscal_year != evidence.fiscal_year
    ):
        return False

    if (
        claim.quarter is not None
        and claim.quarter != evidence.quarter
    ):
        return False

    if (
        claim.direction != GrowthDirection.UNKNOWN
        and claim.direction != evidence.direction
    ):
        return False

    return True


class FinancialFactAlignmentEngine:

    def __init__(self, extractor=None):

        self.extractor = (
            extractor
            if extractor is not None
            else FinancialFactExtractor()
        )

    def verify_claim(
        self,
        claim,
        evidence_registry,
        company=None,
    ):

        started = time.perf_counter()

        if not claim.evidence_ids:

            raise ValueError(
                "Claim requires evidence citations"
            )

        for evidence_id in claim.evidence_ids:

            if evidence_id not in evidence_registry:

                raise ValueError(
                    f"Unknown evidence: {evidence_id}"
                )

        extracted_claim = self.extractor.extract(
            claim.claim,
            company=company,
        )

        def finish(
            status,
            matches=None,
            warnings=None,
        ):

            matches = matches or []

            matched = sum(
                item.matched
                for item in matches
            )

            return FactAlignmentResult(

                claim=claim.claim,

                status=status,

                total_facts=len(
                    extracted_claim.facts
                ),

                matched_facts=matched,

                unmatched_facts=(
                    len(extracted_claim.facts)
                    - matched
                ),

                matches=matches,

                warnings=warnings or [],

                latency_ms=(
                    time.perf_counter()
                    - started
                ) * 1000,

                version=FACT_ALIGNMENT_VERSION,
            )

        if extracted_claim.unresolved_values:

            return finish(
                FactAlignmentStatus.AMBIGUOUS,
                warnings=[
                    "One or more claim values "
                    "could not be reliably bound."
                ] + extracted_claim.warnings,
            )

        if not extracted_claim.facts:

            return finish(
                FactAlignmentStatus.NOT_APPLICABLE
            )

        evidence_by_id = {}

        ambiguous_evidence = False

        for evidence_id in dict.fromkeys(
            claim.evidence_ids
        ):

            source = evidence_registry[evidence_id]

            if isinstance(source, str):

                text = source

                source_company = None

            else:

                text = source.text

                source_company = getattr(
                    source,
                    "ticker",
                    None,
                )

            extracted = self.extractor.extract(
                text,
                company=source_company,
                evidence_id=evidence_id,
            )

            evidence_by_id[evidence_id] = (
                extracted.facts
            )

            if extracted.unresolved_values:

                ambiguous_evidence = True

        matches = []

        for claim_fact in extracted_claim.facts:

            matched_ids = []

            for evidence_id, facts in (
                evidence_by_id.items()
            ):

                if any(
                    facts_align(
                        claim_fact,
                        evidence_fact,
                    )
                    for evidence_fact in facts
                ):

                    matched_ids.append(evidence_id)

            matches.append(
                FactMatch(

                    claim_fact=claim_fact,

                    matched=bool(matched_ids),

                    evidence_ids=matched_ids,

                    reason=(
                        "Structured relationship matched."
                        if matched_ids
                        else "No matching financial relationship."
                    ),
                )
            )

        if all(item.matched for item in matches):

            common_ids = set(
                matches[0].evidence_ids
            )

            for item in matches[1:]:

                common_ids.intersection_update(
                    item.evidence_ids
                )

            if common_ids:

                return finish(
                    FactAlignmentStatus.MATCHED,
                    matches,
                )

            return finish(
                FactAlignmentStatus.AMBIGUOUS,
                matches,
                warnings=[
                    "No single passage supports "
                    "all structured claim facts."
                ],
            )

        if ambiguous_evidence:

            return finish(
                FactAlignmentStatus.AMBIGUOUS,
                matches,
                warnings=[
                    "Evidence contains unresolved "
                    "financial relationships."
                ],
            )

        return finish(
            FactAlignmentStatus.MISMATCHED,
            matches,
        )
