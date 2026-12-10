from datetime import timedelta
from decimal import Decimal

from segments.schemas import SegmentRequest

from segments.store import SegmentFactStore

from segments.engine import SegmentIntelligenceEngine

from segments.calculations import (
    growth,
    growth_contribution,
)

from segments.historical_schemas import (
    HistoricalSegmentRequest,
    SegmentGrowthRow,
    HistoricalConcentration,
)


ZERO = Decimal("0")


class HistoricalSegmentEngine:

    def __init__(self, store, registry):

        self.store = store

        self.registry = registry

    def analyze(self, request):

        request = HistoricalSegmentRequest.model_validate(
            request.model_dump(mode="python")
        )

        def empty(status, reason):

            return {
                "status": status,
                "request": request.model_dump(mode="json"),
                "segments": [],
                "evidence": [],
                "warnings": [reason],
            }

        prior_days = (
            request.prior_end - request.prior_start
        ).days + 1

        current_days = (
            request.current_end - request.current_start
        ).days + 1

        if not (
            350 <= prior_days <= 385
            and 350 <= current_days <= 385
        ):

            return empty(
                "blocked",
                "Only annual periods supported",
            )

        if (
            request.prior_end + timedelta(days=1)
            != request.current_start
        ):

            return empty(
                "blocked",
                "Annual periods are not contiguous",
            )

        try:

            prior_taxonomy = self.registry.resolve(
                ticker=request.ticker,
                segment_type=request.segment_type,
                start_date=request.prior_start,
                end_date=request.prior_end,
                as_of=request.as_of,
            )

            current_taxonomy = self.registry.resolve(
                ticker=request.ticker,
                segment_type=request.segment_type,
                start_date=request.current_start,
                end_date=request.current_end,
                as_of=request.as_of,
            )

        except ValueError as error:

            return empty("blocked", str(error))

        if (
            prior_taxonomy.reporting_definition_id
            != current_taxonomy.reporting_definition_id
        ):

            return empty(
                "blocked",
                "Reporting definitions differ",
            )

        if (
            prior_taxonomy.axis != current_taxonomy.axis
            or prior_taxonomy.revenue_concept
            != current_taxonomy.revenue_concept
        ):

            return empty(
                "blocked",
                "XBRL reporting definitions differ",
            )

        prior_members = {
            member.canonical_id: member
            for member in prior_taxonomy.members
        }

        current_members = {
            member.canonical_id: member
            for member in current_taxonomy.members
        }

        if set(prior_members) != set(current_members):

            return empty(
                "blocked",
                "Segment membership changed",
            )

        if any(
            prior_members[key].raw_member
            != current_members[key].raw_member
            for key in prior_members
        ):

            return empty(
                "blocked",
                "Raw member definitions changed",
            )

        def build_request(taxonomy, start, end):

            return SegmentRequest(
                ticker=request.ticker,
                axis=taxonomy.axis,
                members=[
                    member.raw_member
                    for member in taxonomy.members
                ],
                revenue_concept=taxonomy.revenue_concept,
                start_date=start,
                end_date=end,
                as_of=request.as_of,
            )

        prior_request = build_request(
            prior_taxonomy,
            request.prior_start,
            request.prior_end,
        )

        current_request = build_request(
            current_taxonomy,
            request.current_start,
            request.current_end,
        )

        current_candidates = (
            self.store.candidate_filings(
                current_request
            )
        )

        if not current_candidates:

            return empty(
                "unavailable",
                "No current annual filing",
            )

        filing_date, accessions = current_candidates[0]

        if len(accessions) != 1:

            return empty(
                "blocked",
                "Ambiguous current filing",
            )

        accession = accessions[0]

        # Restrict both periods to the same filing.
        restricted_facts = [

            fact

            for fact in self.store.facts

            if fact.ticker == request.ticker

            and fact.accession == accession

            and fact.filing_date == filing_date

            and fact.filing_date <= request.as_of

            and fact.form == "10-K"
        ]

        if not restricted_facts:

            return empty(
                "unavailable",
                "Current annual 10-K facts unavailable",
            )

        hashes = {
            fact.document_sha256
            for fact in restricted_facts
        }

        if len(hashes) != 1:

            return empty(
                "blocked",
                "Inconsistent filing document hashes",
            )

        # Require the reviewed definition to refer
        # to the filing used for this comparison.
        if (
            prior_taxonomy.source_accession != accession
            or current_taxonomy.source_accession != accession
        ):

            return empty(
                "blocked",
                "Taxonomy not reviewed for selected filing",
            )

        engine = SegmentIntelligenceEngine(
            SegmentFactStore(restricted_facts)
        )

        prior = engine.analyze(prior_request)

        current = engine.analyze(current_request)

        for label, result in [
            ("Prior", prior),
            ("Current", current),
        ]:

            if result["status"] not in {
                "success", "partial"
            }:

                return empty(
                    result["status"],
                    f"{label} segment table unavailable",
                )

            if not result["reconciliation"]["reconciled"]:

                return empty(
                    "blocked",
                    f"{label} revenue reconciliation failed",
                )

        prior_total = prior["reconciliation"][
            "consolidated_revenue"
        ]

        current_total = current["reconciliation"][
            "consolidated_revenue"
        ]

        prior_rows = {
            row["member"]: row
            for row in prior["segments"]
        }

        current_rows = {
            row["member"]: row
            for row in current["segments"]
        }

        rows = []

        for canonical_id in sorted(prior_members):

            prior_member = prior_members[canonical_id]

            current_member = current_members[canonical_id]

            old = prior_rows[prior_member.raw_member]

            new = current_rows[current_member.raw_member]

            old_margin = old["operating_margin"]

            new_margin = new["operating_margin"]

            margin_change = (

                new_margin - old_margin

                if old_margin is not None
                and new_margin is not None

                else None
            )

            row = SegmentGrowthRow(
                canonical_id=canonical_id,
                display_name=current_member.display_name,
                prior_revenue=old["revenue"],
                current_revenue=new["revenue"],
                revenue_change=(
                    new["revenue"] - old["revenue"]
                ),
                revenue_growth=growth(
                    new["revenue"],
                    old["revenue"],
                ),
                growth_contribution=growth_contribution(
                    new["revenue"],
                    old["revenue"],
                    prior_total,
                ),
                prior_share=old[
                    "normalized_segment_share"
                ],
                current_share=new[
                    "normalized_segment_share"
                ],
                share_change=(
                    new["normalized_segment_share"]
                    - old["normalized_segment_share"]
                ),
                prior_operating_margin=old_margin,
                current_operating_margin=new_margin,
                margin_change=margin_change,
                prior_fact_id=old["revenue_fact_id"],
                current_fact_id=new["revenue_fact_id"],
            )

            rows.append(row)

        consolidated_growth = growth(
            current_total,
            prior_total,
        )

        explained_growth = sum(
            (
                row.growth_contribution
                for row in rows
            ),
            ZERO,
        )

        residual = (
            consolidated_growth - explained_growth
        )

        tolerance = (
            prior["reconciliation"]["tolerance"]
            + current["reconciliation"]["tolerance"]
        ) / prior_total

        if abs(residual) > tolerance:

            return empty(
                "blocked",
                "Growth attribution reconciliation failed",
            )

        old_stats = prior["concentration"]

        new_stats = current["concentration"]

        concentration = HistoricalConcentration(
            prior_hhi=old_stats["hhi"],
            current_hhi=new_stats["hhi"],
            hhi_change=(
                new_stats["hhi"] - old_stats["hhi"]
            ),
            prior_effective_segments=old_stats[
                "effective_segments"
            ],
            current_effective_segments=new_stats[
                "effective_segments"
            ],
            prior_largest_share=old_stats[
                "largest_segment_share"
            ],
            current_largest_share=new_stats[
                "largest_segment_share"
            ],
        )

        evidence = {
            item["fact_id"]: item

            for item in [
                *prior["evidence"],
                *current["evidence"],
            ]
        }

        return {
            "status": "partial",
            "request": request.model_dump(mode="json"),
            "accession": accession,
            "filing_date": filing_date.isoformat(),
            "document_sha256": next(iter(hashes)),
            "taxonomy_ids": [
                prior_taxonomy.taxonomy_id,
                current_taxonomy.taxonomy_id,
            ],
            "prior_revenue": prior_total,
            "current_revenue": current_total,
            "consolidated_growth": consolidated_growth,
            "explained_growth": explained_growth,
            "unexplained_growth": residual,
            "attribution_tolerance": tolerance,
            "segments": [
                row.model_dump(mode="json")
                for row in rows
            ],
            "concentration": concentration.model_dump(
                mode="json"
            ),
            "evidence": list(evidence.values()),
            "warnings": [
                *prior["warnings"],
                *current["warnings"],
            ],
            "limitations": [
                "Same-filing comparison policy.",
                "Reviewed taxonomy metadata is caller-supplied.",
                "Operating income is not independently reconciled.",
                "52/53-week differences are not normalized.",
                "Revenue shares are normalized to segment totals.",
                "Historical growth is not a forecast.",
            ],
        }
