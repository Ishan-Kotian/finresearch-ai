from segments.store import SegmentFactStore

from segments.schemas import SegmentRequest

from segments.calculations import (
    reconcile_revenue,
    concentration,
    operating_margin,
)

from segments.settings import SEGMENT_LIMITATIONS


class SegmentIntelligenceEngine:

    def __init__(self, store=None):

        self.store = (
            store
            if store is not None
            else SegmentFactStore.from_parquet()
        )

    def analyze(self, request):

        request = SegmentRequest.model_validate(
            request.model_dump(mode="python")
        )

        def empty(status, reason):

            return {
                "status": status,
                "request": request.model_dump(mode="json"),
                "segments": [],
                "evidence": [],
                "warnings": [reason],
                "limitations": SEGMENT_LIMITATIONS,
            }

        candidates = self.store.candidate_filings(
            request
        )

        if not candidates:

            return empty(
                "unavailable",
                "No eligible filing",
            )

        filing_date, accessions = candidates[0]

        if len(accessions) != 1:

            return empty(
                "blocked",
                "Ambiguous latest filing",
            )

        accession = accessions[0]

        concept = (
            "us-gaap:" + request.revenue_concept
        )

        def retrieve(concept, dimensions):

            return self.store.retrieve(
                ticker=request.ticker,
                concept=concept,
                dimensions=dimensions,
                start_date=request.start_date,
                end_date=request.end_date,
                as_of=request.as_of,
                accession=accession,
            )

        consolidated = retrieve(concept, {})

        if consolidated["status"] != "found":

            return empty(
                consolidated["status"],
                "Consolidated revenue unavailable or conflicting",
            )

        total_fact = consolidated["fact"]

        selected = []

        for member in request.members:

            result = retrieve(
                concept,
                {request.axis: member},
            )

            if result["status"] != "found":

                return empty(
                    result["status"],
                    f"Revenue unavailable or conflicting: {member}",
                )

            selected.append(result["fact"])

        reconciliation = reconcile_revenue(
            [fact.value for fact in selected],
            total_fact.value,
        )

        if not reconciliation["reconciled"]:

            return empty(
                "blocked",
                "Segment revenue does not reconcile",
            )

        stats = concentration(
            [fact.value for fact in selected]
        )

        rows = []

        evidence = [total_fact, *selected]

        warnings = []

        for index, fact in enumerate(selected):

            member = request.members[index]

            profit = retrieve(
                "us-gaap:OperatingIncomeLoss",
                {request.axis: member},
            )

            profit_value = None

            margin = None

            profit_fact_id = None

            if profit["status"] == "found":

                profit_fact = profit["fact"]

                profit_value = profit_fact.value

                margin = operating_margin(
                    profit_value,
                    fact.value,
                )

                profit_fact_id = profit_fact.fact_id

                evidence.append(profit_fact)

            else:

                warnings.append(
                    f"{member}: operating income unavailable"
                )

            rows.append({
                "member": member,
                "revenue": fact.value,
                "share_of_consolidated_revenue":
                    fact.value / total_fact.value,
                "normalized_segment_share":
                    stats["shares"][index],
                "operating_income": profit_value,
                "operating_margin": margin,
                "revenue_fact_id": fact.fact_id,
                "operating_income_fact_id": profit_fact_id,
            })

        return {
            "status": "partial",
            "request": request.model_dump(mode="json"),
            "accession": accession,
            "filing_date": filing_date.isoformat(),
            "segments": rows,
            "reconciliation": reconciliation,
            "concentration": {
                "hhi": stats["hhi"],
                "effective_segments":
                    stats["effective_segments"],
                "largest_segment_share":
                    stats["largest_segment_share"],
            },
            "evidence": [
                fact.model_dump(mode="json")
                for fact in evidence
            ],
            "warnings": warnings,
            "limitations": [
                *SEGMENT_LIMITATIONS,
                "Segment membership is caller-specified.",
                "Operating income is not independently reconciled.",
            ],
        }
