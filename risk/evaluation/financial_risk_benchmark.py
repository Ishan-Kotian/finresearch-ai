import json
import time

from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

from risk.schemas import RiskResearchRequest

from risk.financial_engine import FinancialRiskEngine

from risk.financial_specs import FINANCIAL_CATEGORIES

from risk.settings import (
    RISK_OUTPUT_DIR,
    SUPPORTED_TICKERS,
)


def main():

    engine = FinancialRiskEngine()

    as_of = date(2026, 11, 4)

    records = []

    indicator_records = []

    started = time.perf_counter()

    for ticker in SUPPORTED_TICKERS:

        for year in [2023, 2024, 2025]:

            request = RiskResearchRequest(
                question="Assess annual financial risk",
                tickers=[ticker],
                fiscal_year=year,
                as_of=as_of,
                start_date=date(year, 1, 1),
                end_date=date(year, 12, 31),
                categories=sorted(
                    FINANCIAL_CATEGORIES,
                    key=lambda category: category.value,
                ),
                include_qualitative=False,
            )

            result = engine.analyze(request)

            records.append(
                result.model_dump(mode="json")
            )

            for item in result.indicators:

                indicator_records.append({
                    "fiscal_year": year,
                    **item.model_dump(mode="json"),
                })

            print(
                f"{ticker} FY{year} | "
                f"{result.status.value:12s} | "
                f"coverage="
                f"{result.coverage.coverage_ratio:.0%} | "
                f"{result.latency_ms:.2f} ms"
            )

    assessed = sum(
        item["severity"] != "unassessed"
        for item in indicator_records
    )

    cutoff_violations = 0

    scope_violations = 0

    citation_violations = 0

    for record in records:

        sources = {
            item["evidence_id"]: item
            for item in record["evidence"]
        }

        for item in record["evidence"]:

            if (
                item["observation_date"] > as_of.isoformat()
                or item["available_date"] > as_of.isoformat()
            ):

                cutoff_violations += 1

            if item["ticker"] not in record["request"]["tickers"]:

                scope_violations += 1

        for item in record["indicators"]:

            for key in item["evidence_ids"]:

                if (
                    key not in sources
                    or sources[key]["ticker"] != item["ticker"]
                ):

                    citation_violations += 1

    latencies = [
        record["latency_ms"]
        for record in records
    ]

    report = {
        "total_requests": len(records),
        "expected_indicators": len(records) * 10,
        "total_indicators": len(indicator_records),
        "assessed_indicators": assessed,
        "indicator_coverage": (
            assessed / (len(records) * 10)
        ),
        "mean_category_coverage": float(
            np.mean([
                record["coverage"]["coverage_ratio"]
                for record in records
            ])
        ),
        "status_distribution": dict(
            Counter(
                record["status"]
                for record in records
            )
        ),
        "severity_distribution": dict(
            Counter(
                item["severity"]
                for item in indicator_records
            )
        ),
        "cutoff_violations": cutoff_violations,
        "scope_violations": scope_violations,
        "citation_violations": citation_violations,
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "llm_calls": 0,
        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        RISK_OUTPUT_DIR
        / "financial_risk_benchmark.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )

    (
        RISK_OUTPUT_DIR
        / "financial_risk_benchmark_records.json"
    ).write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    pd.DataFrame(
        indicator_records
    ).to_csv(
        RISK_OUTPUT_DIR
        / "financial_risk_indicators.csv",
        index=False,
    )

    print("\nFINANCIAL RISK BENCHMARK")

    print(
        json.dumps(report, indent=2)
    )

    if (
        cutoff_violations
        or scope_violations
        or citation_violations
        or len(indicator_records) != len(records) * 10
        or any(
            record["status"] in {"failed", "blocked"}
            for record in records
        )
    ):

        raise SystemExit(
            "Financial risk benchmark failed"
        )


if __name__ == "__main__":

    main()
