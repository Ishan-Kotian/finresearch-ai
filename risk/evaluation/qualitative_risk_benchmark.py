import json
import time

from collections import Counter
from datetime import date

import numpy as np

from risk.schemas import RiskResearchRequest

from risk.qualitative_engine import (
    QualitativeRiskEngine,
)

from risk.settings import RISK_OUTPUT_DIR


CASES = [

    ("NVDA", "supply_chain"),
    ("NVDA", "regulatory"),

    ("MSFT", "technology"),
    ("MSFT", "competitive"),

    ("AAPL", "supply_chain"),
    ("AAPL", "regulatory"),

    ("GOOGL", "competitive"),
    ("GOOGL", "regulatory"),

    ("AMD", "technology"),
    ("AMD", "operational"),
]


def main():

    engine = QualitativeRiskEngine()

    records = []

    started = time.perf_counter()

    for ticker, category in CASES:

        request = RiskResearchRequest(
            question="Assess disclosed qualitative risk",
            tickers=[ticker],
            categories=[category],
            start_date=date(2024, 1, 1),
            end_date=date(2026, 11, 4),
            as_of=date(2026, 11, 4),
            include_qualitative=True,
        )

        result = engine.analyze(
            request,
            mode="fast",
            max_tasks=1,
        )

        records.append(
            result.model_dump(mode="json")
        )

        print(
            f"{ticker:5s} | "
            f"{category:15s} | "
            f"{result.status.value:12s} | "
            f"findings={len(result.findings)} | "
            f"{result.latency_ms / 1000:.2f}s",
            flush=True,
        )

    cutoff_violations = 0

    scope_violations = 0

    citation_violations = 0

    severity_violations = 0

    for record in records:

        request = record["request"]

        sources = {
            item["evidence_id"]: item
            for item in record["evidence"]
        }

        for source in record["evidence"]:

            if not (
                request["start_date"]
                <= source["available_date"]
                <= request["end_date"]
                <= request["as_of"]
            ):

                cutoff_violations += 1

            if source["ticker"] not in request["tickers"]:

                scope_violations += 1

        for finding in record["findings"]:

            if finding["severity"] != "unassessed":

                severity_violations += 1

            if (
                finding["ticker"] not in request["tickers"]
                or finding["category"] not in request["categories"]
            ):

                scope_violations += 1

            for key in finding["evidence_ids"]:

                if (
                    key not in sources
                    or sources[key]["ticker"] != finding["ticker"]
                ):

                    citation_violations += 1

    covered = sum(
        bool(record["findings"])
        for record in records
    )

    latencies = [
        record["latency_ms"]
        for record in records
    ]

    report = {
        "total_requests": len(records),
        "requests_with_findings": covered,
        "disclosure_coverage": covered / len(records),
        "total_findings": sum(
            len(record["findings"])
            for record in records
        ),
        "total_evidence_records": sum(
            len(record["evidence"])
            for record in records
        ),
        "status_distribution": dict(
            Counter(
                record["status"]
                for record in records
            )
        ),
        "cutoff_violations": cutoff_violations,
        "scope_violations": scope_violations,
        "citation_violations": citation_violations,
        "severity_violations": severity_violations,
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, payload in [
        (
            "qualitative_risk_benchmark.json",
            report,
        ),
        (
            "qualitative_risk_benchmark_records.json",
            records,
        ),
    ]:

        (
            RISK_OUTPUT_DIR / name
        ).write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            )
        )

    print("\nQUALITATIVE RISK BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        cutoff_violations
        or scope_violations
        or citation_violations
        or severity_violations
        or any(
            record["status"] in {"failed", "blocked"}
            for record in records
        )
    ):

        raise SystemExit(
            "Qualitative benchmark integrity failure"
        )

    if covered == 0:

        raise SystemExit(
            "No accepted qualitative findings"
        )


if __name__ == "__main__":

    main()
