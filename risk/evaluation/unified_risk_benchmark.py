import argparse
import json
import time

from collections import Counter
from datetime import date

import numpy as np

from risk.schemas import RiskResearchRequest

from risk.taxonomy import RiskCategory

from risk.unified_engine import UnifiedRiskEngine

from risk.settings import (
    SUPPORTED_TICKERS,
    RISK_OUTPUT_DIR,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--include-qualitative",
        action="store_true",
    )

    args = parser.parse_args()

    engine = UnifiedRiskEngine()

    records = []

    started = time.perf_counter()

    scopes = [
        [ticker]
        for ticker in SUPPORTED_TICKERS
    ]

    scopes.append(list(SUPPORTED_TICKERS))

    for tickers in scopes:

        request = RiskResearchRequest(
            question="Assess unified company risk",
            tickers=tickers,
            fiscal_year=2025,
            start_date=date(2024, 1, 1),
            end_date=date(2025, 12, 31),
            as_of=date(2026, 11, 4),
            categories=list(RiskCategory),
            include_qualitative=args.include_qualitative,
        )

        result = engine.analyze(
            request,
            max_qualitative_tasks=5,
        )

        records.append(
            result.model_dump(mode="json")
        )

        print(
            f"{','.join(tickers):25s} | "
            f"{result.status.value:12s} | "
            f"quant="
            f"{result.quantitative_coverage.coverage_ratio:.0%} | "
            f"qual="
            f"{result.qualitative_coverage.coverage_ratio:.0%} | "
            f"{result.latency_ms:.2f} ms",
            flush=True,
        )

    cutoff_violations = 0

    scope_violations = 0

    citation_violations = 0

    duplicate_evidence = 0

    severity_violations = 0

    for record in records:

        request = record["request"]

        sources = {
            item["evidence_id"]: item
            for item in record["evidence"]
        }

        duplicate_evidence += (
            len(record["evidence"])
            - len(sources)
        )

        for source in sources.values():

            if source["ticker"] not in request["tickers"]:

                scope_violations += 1

            if (
                source["observation_date"]
                > request["as_of"]
            ):

                cutoff_violations += 1

            available = source["available_date"]

            if (
                available is not None
                and available > request["as_of"]
            ):

                cutoff_violations += 1

        for item in (
            record["indicators"]
            + record["findings"]
        ):

            if item["ticker"] not in request["tickers"]:

                scope_violations += 1

            for key in item["evidence_ids"]:

                if (
                    key not in sources
                    or sources[key]["ticker"] != item["ticker"]
                ):

                    citation_violations += 1

        for item in record["findings"]:

            if item["severity"] != "unassessed":

                severity_violations += 1

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    quant_requested = sum(
        item["quantitative_coverage"]["requested"]
        for item in records
    )

    quant_assessed = sum(
        item["quantitative_coverage"]["assessed"]
        for item in records
    )

    qual_requested = sum(
        item["qualitative_coverage"]["requested"]
        for item in records
    )

    qual_assessed = sum(
        item["qualitative_coverage"]["assessed"]
        for item in records
    )

    report = {
        "total_requests": len(records),
        "qualitative_enabled": args.include_qualitative,
        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),
        "total_indicators": sum(
            len(item["indicators"])
            for item in records
        ),
        "total_findings": sum(
            len(item["findings"])
            for item in records
        ),
        "total_evidence": sum(
            len(item["evidence"])
            for item in records
        ),
        "quantitative_coverage": (
            quant_assessed / quant_requested
            if quant_requested else None
        ),
        "qualitative_coverage": (
            qual_assessed / qual_requested
            if qual_requested else None
        ),
        "cutoff_violations": cutoff_violations,
        "scope_violations": scope_violations,
        "citation_violations": citation_violations,
        "duplicate_evidence": duplicate_evidence,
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

    suffix = (
        "full"
        if args.include_qualitative
        else "quantitative"
    )

    for name, payload in [
        (
            f"unified_benchmark_{suffix}.json",
            report,
        ),
        (
            f"unified_benchmark_{suffix}_records.json",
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

    print("\nUNIFIED RISK BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        cutoff_violations
        or scope_violations
        or citation_violations
        or duplicate_evidence
        or severity_violations
        or any(
            item["status"] in {
                "blocked",
                "failed",
            }
            for item in records
        )
    ):

        raise SystemExit(
            "Unified benchmark integrity failure"
        )

    if quant_assessed == 0:

        raise SystemExit(
            "No quantitative categories assessed"
        )

    if (
        args.include_qualitative
        and qual_assessed == 0
    ):

        raise SystemExit(
            "No qualitative disclosures accepted"
        )


if __name__ == "__main__":

    main()
