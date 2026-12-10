import argparse
import json

from collections import Counter

from datetime import date

import numpy as np
import pandas as pd

from competitor.qualitative_engine import (
    QualitativeCompetitorEngine,
)

from competitor.qualitative_schemas import (
    QualitativePeerRequest,
)

from competitor.settings import (
    COMPETITOR_OUTPUT_DIR,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["fast", "deep"],
        default="fast",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    engine = QualitativeCompetitorEngine()

    cases = [

        (
            "NVDA",
            "competitive_advantages",
        ),

        (
            "AMD",
            "competitive_threats",
        ),

        (
            "MSFT",
            "business_strategy",
        ),

        (
            "GOOGL",
            "growth_opportunities",
        ),

        (
            "AAPL",
            "product_differentiation",
        ),

        (
            "NVDA",
            "ecosystem_strength",
        ),

        (
            "AMD",
            "competitor_mentions",
        ),

        (
            "MSFT",
            "innovation_strategy",
        ),

        (
            "GOOGL",
            "business_weaknesses",
        ),

        (
            "AAPL",
            "barriers_to_entry",
        ),
    ]

    if args.smoke:

        cases = cases[:2]

    records = []

    outputs = []

    for ticker, dimension in cases:

        request = QualitativePeerRequest(

            tickers=[ticker],

            dimensions=[dimension],

            start_date=date(2024, 1, 1),

            as_of=date(2026, 11, 4),

            mode=args.mode,

            max_tasks=1,
        )

        result = engine.analyze(request)

        sources = {

            source.evidence_id: source

            for source in result.evidence
        }

        cutoff_violations = sum(

            source.filing_date > request.as_of

            or source.filing_date < request.start_date

            for source in result.evidence
        )

        scope_violations = sum(

            source.ticker != ticker

            for source in result.evidence
        )

        citation_violations = 0

        for finding in result.findings:

            if finding.ticker != ticker:

                scope_violations += 1

            for evidence_id in finding.evidence_ids:

                source = sources.get(evidence_id)

                if source is None:

                    citation_violations += 1

                elif source.ticker != finding.ticker:

                    scope_violations += 1

        record = {

            "ticker": ticker,

            "dimension": dimension,

            "mode": args.mode,

            "status": result.status.value,

            "task_status": result.tasks[0].status.value,

            "covered": bool(result.covered_tasks),

            "findings": len(result.findings),

            "sources": len(result.evidence),

            "cutoff_violations": cutoff_violations,

            "scope_violations": scope_violations,

            "citation_violations": citation_violations,

            "latency_ms": result.latency_ms,
        }

        records.append(record)

        outputs.append(
            result.model_dump(mode="json")
        )

        print(

            ticker,

            dimension,

            result.status.value,

            f"findings={len(result.findings)}",

            f"{result.latency_ms / 1000:.2f}s",

            sep=" | ",

            flush=True,
        )

    latencies = [

        item["latency_ms"]

        for item in records
    ]

    covered = sum(
        item["covered"]
        for item in records
    )

    report = {

        "mode": args.mode,

        "requests": len(records),

        "covered_requests": covered,

        "evidence_coverage": covered / len(records),

        "total_findings": sum(
            item["findings"]
            for item in records
        ),

        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),

        "task_status_distribution": dict(
            Counter(
                item["task_status"]
                for item in records
            )
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "evaluation_type": (
            "development_evidence_coverage"
        ),

        "human_ground_truth_available": False,
    }

    violation_fields = [

        "cutoff_violations",

        "scope_violations",

        "citation_violations",
    ]

    for field in violation_fields:

        report[field] = sum(

            item[field]

            for item in records
        )

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = args.mode + (
        "_smoke" if args.smoke else ""
    )

    (
        COMPETITOR_OUTPUT_DIR
        / f"qualitative_benchmark_{suffix}.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )

    (
        COMPETITOR_OUTPUT_DIR
        / f"qualitative_outputs_{suffix}.json"
    ).write_text(
        json.dumps(
            outputs,
            indent=2,
            allow_nan=False,
        )
    )

    pd.DataFrame(records).to_csv(

        COMPETITOR_OUTPUT_DIR

        / f"qualitative_records_{suffix}.csv",

        index=False,
    )

    print("\nQUALITATIVE BENCHMARK")

    print(json.dumps(report, indent=2))

    if any(
        report[field]
        for field in violation_fields
    ):

        raise SystemExit(
            "Evidence integrity acceptance failed"
        )

    if report["status_distribution"].get("failed", 0):

        raise SystemExit(
            "Runtime acceptance failed"
        )

    if covered == 0:

        raise SystemExit(
            "No usable competitive evidence recovered"
        )


if __name__ == "__main__":

    main()
