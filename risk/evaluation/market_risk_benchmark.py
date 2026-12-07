import json
import time

from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

from risk.schemas import RiskResearchRequest

from risk.market_engine import MarketRiskEngine

from risk.settings import (
    SUPPORTED_TICKERS,
    RISK_OUTPUT_DIR,
)


PERIODS = {
    "2023": (
        date(2023, 1, 1),
        date(2023, 12, 31),
    ),
    "2024": (
        date(2024, 1, 1),
        date(2024, 12, 31),
    ),
    "2025": (
        date(2025, 1, 1),
        date(2025, 12, 31),
    ),
    "2026_YTD": (
        date(2026, 1, 1),
        date(2026, 11, 4),
    ),
}


def main():

    engine = MarketRiskEngine()

    records = []

    indicators = []

    started = time.perf_counter()

    for ticker in SUPPORTED_TICKERS:

        for label, dates in PERIODS.items():

            request = RiskResearchRequest(
                question="Assess historical market risk",
                tickers=[ticker],
                start_date=dates[0],
                end_date=dates[1],
                as_of=date(2026, 11, 4),
                categories=["market", "tail_risk"],
                include_qualitative=False,
            )

            result = engine.analyze(request)

            records.append(
                result.model_dump(mode="json")
            )

            for item in result.indicators:

                indicators.append({
                    "period": label,
                    **item.model_dump(mode="json"),
                })

            print(
                f"{ticker:5s} | "
                f"{label:10s} | "
                f"{result.status.value:12s} | "
                f"coverage="
                f"{result.coverage.coverage_ratio:.0%} | "
                f"{result.latency_ms:.2f} ms"
            )

    cutoff_violations = 0

    scope_violations = 0

    citation_violations = 0

    calendar_violations = 0

    tail_risk_violations = 0

    for record in records:

        request = record["request"]

        evidence = {
            item["evidence_id"]: item
            for item in record["evidence"]
        }

        for item in record["evidence"]:

            if not (
                request["start_date"]
                <= item["observation_date"]
                <= request["end_date"]
                <= request["as_of"]
            ):

                cutoff_violations += 1

            if item["ticker"] not in request["tickers"]:

                scope_violations += 1

            if not item["metadata"]["calendar_complete"]:

                calendar_violations += 1

        for item in record["indicators"]:

            for key in item["evidence_ids"]:

                if (
                    key not in evidence
                    or evidence[key]["ticker"] != item["ticker"]
                ):

                    citation_violations += 1

        values = {
            item["name"]: item["value"]
            for item in record["indicators"]
        }

        var = values.get("historical_var")

        es = values.get("expected_shortfall")

        if (
            var is not None
            and es is not None
            and es + 1e-12 < var
        ):

            tail_risk_violations += 1

    assessed = sum(
        item["severity"] != "unassessed"
        for item in indicators
    )

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    expected = len(records) * 4

    report = {
        "total_requests": len(records),
        "expected_indicators": expected,
        "total_indicators": len(indicators),
        "assessed_indicators": assessed,
        "indicator_coverage": assessed / expected,
        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),
        "severity_distribution": dict(
            Counter(
                item["severity"]
                for item in indicators
            )
        ),
        "cutoff_violations": cutoff_violations,
        "scope_violations": scope_violations,
        "citation_violations": citation_violations,
        "calendar_violations": calendar_violations,
        "tail_risk_violations": tail_risk_violations,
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

    for name, payload in [
        ("market_risk_benchmark.json", report),
        ("market_risk_benchmark_records.json", records),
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

    pd.DataFrame(
        indicators
    ).to_csv(
        RISK_OUTPUT_DIR
        / "market_risk_indicators.csv",
        index=False,
    )

    print("\nMARKET RISK BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        cutoff_violations
        or scope_violations
        or citation_violations
        or calendar_violations
        or tail_risk_violations
        or len(indicators) != expected
        or any(
            record["status"] in {
                "failed",
                "blocked",
            }
            for record in records
        )
    ):

        raise SystemExit(
            "Market risk benchmark failed"
        )

    if assessed == 0:

        raise SystemExit(
            "No market risk indicators assessed"
        )


if __name__ == "__main__":

    main()
