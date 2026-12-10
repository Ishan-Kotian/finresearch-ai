import json
import statistics
import time

from datetime import date
from decimal import Decimal

from segments.schemas import DimensionalFact

from segments.store import SegmentFactStore

from segments.taxonomy import (
    SegmentTaxonomy,
    SegmentMember,
    TaxonomyRegistry,
)

from segments.historical_schemas import (
    HistoricalSegmentRequest,
)

from segments.historical_engine import (
    HistoricalSegmentEngine,
)

from segments.settings import (
    SEGMENT_OUTPUT_DIR,
    SUPPORTED_TICKERS,
)


def run_case(ticker, scenario):

    axis = "synthetic:BusinessSegmentsAxis"

    accession = f"synthetic-{ticker}"

    filed = date(2026, 2, 20)

    concept = (
        "RevenueFromContractWithCustomerExcludingAssessedTax"
    )

    source = "https://www.sec.gov/Archives/synthetic.htm"

    facts = []

    for year, values in [
        (2024, [10000000, 6000000, 4000000]),
        (2025, [12500000, 8000000, 4500000]),
    ]:

        for member, value in zip(
            [None, "synthetic:A", "synthetic:B"],
            values,
        ):

            facts.append(
                DimensionalFact(
                    ticker=ticker,
                    accession=accession,
                    form="10-K",
                    filing_date=filed,
                    source_url=source,
                    document_sha256="a" * 64,
                    fact_id=f"{ticker}:{year}:{member}",
                    context_id=f"{year}:{member}",
                    concept="us-gaap:" + concept,
                    metric="revenue",
                    dimensions=(
                        {axis: member}
                        if member else {}
                    ),
                    start_date=date(year, 1, 1),
                    end_date=date(year, 12, 31),
                    value=Decimal(str(value)),
                )
            )

    available_date = filed

    review_status = "reviewed"

    expected = "partial"

    if scenario == "missing_fact":

        facts.pop()

        expected = "unavailable"

    elif scenario == "revenue_mismatch":

        facts[-1].value = Decimal("1000000")

        expected = "blocked"

    elif scenario == "future_taxonomy":

        available_date = date(2027, 1, 1)

        expected = "blocked"

    elif scenario == "unreviewed":

        review_status = "unreviewed"

        expected = "blocked"

    taxonomy = SegmentTaxonomy(
        taxonomy_id=f"{ticker}-synthetic-v1",
        ticker=ticker,
        segment_type="operating_segment",
        axis=axis,
        reporting_definition_id="synthetic-definition",
        members=(
            SegmentMember(
                raw_member="synthetic:A",
                canonical_id="segment_a",
                display_name="Segment A",
            ),
            SegmentMember(
                raw_member="synthetic:B",
                canonical_id="segment_b",
                display_name="Segment B",
            ),
        ),
        effective_start=date(2024, 1, 1),
        available_date=available_date,
        source_accession=accession,
        source_url=source,
        review_status=review_status,
    )

    request = HistoricalSegmentRequest(
        ticker=ticker,
        segment_type="operating_segment",
        prior_start=date(2024, 1, 1),
        prior_end=date(2024, 12, 31),
        current_start=date(2025, 1, 1),
        current_end=date(2025, 12, 31),
        as_of=date(2026, 3, 1),
    )

    engine = HistoricalSegmentEngine(
        SegmentFactStore(facts),
        TaxonomyRegistry(
            taxonomies=(taxonomy,)
        ),
    )

    started = time.perf_counter()

    result = engine.analyze(request)

    latency = (
        time.perf_counter() - started
    ) * 1000

    passed = result["status"] == expected

    if expected == "partial":

        passed = (

            passed

            and result.get("consolidated_growth")
            == Decimal("0.25")

            and result.get("explained_growth")
            == Decimal("0.25")

            and result.get("unexplained_growth") == 0

            and len(result["segments"]) == 2
        )

    else:

        passed = (
            passed
            and not result["segments"]
            and not result["evidence"]
        )

    return {
        "ticker": ticker,
        "scenario": scenario,
        "expected_status": expected,
        "actual_status": result["status"],
        "passed": passed,
        "latency_ms": latency,
    }


def main():

    scenarios = [
        "valid",
        "missing_fact",
        "revenue_mismatch",
        "future_taxonomy",
        "unreviewed",
    ]

    records = [

        run_case(ticker, scenario)

        for ticker in SUPPORTED_TICKERS

        for scenario in scenarios
    ]

    latencies = [
        row["latency_ms"]
        for row in records
    ]

    passed = sum(
        row["passed"] for row in records
    )

    report = {
        "dataset_type": "synthetic",
        "total_cases": len(records),
        "passed": passed,
        "failed": len(records) - passed,
        "accuracy": passed / len(records),
        "mean_latency_ms": statistics.mean(latencies),
        "p95_latency_ms": statistics.quantiles(
            latencies,
            n=100,
            method="inclusive",
        )[94],
        "llm_calls": 0,
        "records": records,
    }

    SEGMENT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        SEGMENT_OUTPUT_DIR
        / "historical_segment_benchmark.json"
    )

    output.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if report["failed"]:

        raise SystemExit("Benchmark failed")


if __name__ == "__main__":
    main()
