import json

from collections import Counter

from datetime import date

from itertools import combinations

import numpy as np

import pandas as pd

from competitor.schemas import (
    FinancialPeerRequest,
)

from competitor.financial_engine import (
    FinancialPeerEngine,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.settings import (
    SUPPORTED_TICKERS,
    COMPETITOR_OUTPUT_DIR,
)


def main():

    engine = FinancialPeerEngine()

    records = []

    metric_records = []

    for year in (2023, 2024, 2025):

        for tickers in combinations(
            SUPPORTED_TICKERS,
            2,
        ):

            request = FinancialPeerRequest(
                tickers=list(tickers),
                fiscal_year=year,
                as_of=date(2026, 11, 4),
                metrics=list(COMPETITOR_METRICS),
            )

            result = engine.analyze(request)

            cutoff_violations = sum(
                source.available_date is None
                or source.available_date > request.as_of
                or source.observation_date > request.as_of
                for source in result.evidence
            )

            scope_violations = sum(
                source.ticker not in request.tickers
                for source in result.evidence
            )

            ranking_violations = sum(
                bool(summary.ranks)
                and not summary.comparable
                for summary in result.summaries
            )

            evidence = {
                source.evidence_id: source
                for source in result.evidence
            }

            citation_violations = sum(
                evidence_id not in evidence
                or evidence[evidence_id].ticker != item.ticker
                for item in result.values
                for evidence_id in item.evidence_ids
            )

            available = sum(
                item.value is not None
                for item in result.values
            )

            comparable = sum(
                item.comparable
                for item in result.summaries
            )

            records.append({
                "tickers": list(tickers),
                "fiscal_year": year,
                "status": result.status.value,
                "expected_values": 30,
                "actual_values": len(result.values),
                "available_values": available,
                "comparable_metrics": comparable,
                "coverage_ratio": result.coverage_ratio,
                "cutoff_violations": cutoff_violations,
                "scope_violations": scope_violations,
                "ranking_violations": ranking_violations,
                "citation_violations": citation_violations,
                "latency_ms": result.latency_ms,
            })

            for item in result.values:

                metric_records.append({
                    "comparison": "-".join(tickers),
                    "fiscal_year": year,
                    **item.model_dump(mode="json"),
                })

            print(
                "-".join(tickers),
                f"FY{year}",
                result.status.value,
                f"{available}/30 values",
                f"{comparable}/15 comparable",
                f"{result.latency_ms:.2f} ms",
                sep=" | ",
            )

    expected_values = sum(
        item["expected_values"]
        for item in records
    )

    available_values = sum(
        item["available_values"]
        for item in records
    )

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    report = {
        "requests": len(records),

        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),

        "expected_metric_values": expected_values,

        "returned_metric_values": sum(
            item["actual_values"]
            for item in records
        ),

        "available_metric_values": available_values,

        "metric_coverage": (
            available_values / expected_values
        ),

        "comparable_metric_groups": sum(
            item["comparable_metrics"]
            for item in records
        ),

        "cutoff_violations": sum(
            item["cutoff_violations"]
            for item in records
        ),

        "scope_violations": sum(
            item["scope_violations"]
            for item in records
        ),

        "ranking_violations": sum(
            item["ranking_violations"]
            for item in records
        ),

        "citation_violations": sum(
            item["citation_violations"]
            for item in records
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "llm_calls": 0,
    }

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, payload in [
        ("financial_benchmark.json", report),
        ("financial_benchmark_records.json", records),
    ]:

        (
            COMPETITOR_OUTPUT_DIR / filename
        ).write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            )
        )

    pd.DataFrame(metric_records).to_csv(
        COMPETITOR_OUTPUT_DIR
        / "financial_metric_records.csv",
        index=False,
    )

    print("\nBENCHMARK REPORT")

    print(json.dumps(report, indent=2))

    violations = sum(
        report[key]
        for key in [
            "cutoff_violations",
            "scope_violations",
            "ranking_violations",
            "citation_violations",
        ]
    )

    if (
        violations
        or report["returned_metric_values"] != expected_values
        or report["available_metric_values"] == 0
        or report["status_distribution"].get("failed", 0)
        or report["status_distribution"].get("blocked", 0)
    ):

        raise SystemExit(
            "Financial benchmark failed"
        )


if __name__ == "__main__":

    main()
