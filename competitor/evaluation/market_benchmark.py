import json

from collections import Counter

from datetime import date

import numpy as np
import pandas as pd

from competitor.market_engine import MarketPeerEngine

from competitor.market_schemas import MarketPeerRequest

from competitor.settings import (
    SUPPORTED_TICKERS,
    COMPETITOR_OUTPUT_DIR,
)


def main():

    engine = MarketPeerEngine()

    records = []

    periods = [
        (
            date(2023, 1, 1),
            date(2023, 12, 31),
        ),
        (
            date(2024, 1, 1),
            date(2024, 12, 31),
        ),
        (
            date(2025, 1, 1),
            date(2025, 12, 31),
        ),
    ]

    for target in SUPPORTED_TICKERS:

        peers = [
            ticker
            for ticker in SUPPORTED_TICKERS
            if ticker != target
        ]

        for start, end in periods:

            for selected in [
                peers[:1],
                peers,
            ]:

                request = MarketPeerRequest(
                    target=target,
                    peers=selected,
                    start_date=start,
                    end_date=end,
                    as_of=date(2026, 11, 4),
                    include_history=True,
                )

                result = engine.analyze(request)

                accepted = result.status.value in {
                    "success",
                    "partial",
                }

                cutoff_violations = sum(
                    item.date > request.end_date
                    or item.date > request.as_of
                    or item.date < request.start_date
                    for item in result.history
                )

                scope_violations = sum(
                    item.ticker not in {
                        target,
                        *selected,
                    }
                    for item in result.evidence
                )

                benchmark_violations = int(
                    target in result.peer_weights
                )

                reconciliation_violations = 0

                if accepted:

                    if not result.history:

                        reconciliation_violations += 1

                    else:

                        last = result.history[-1]

                        expected_relative = (
                            last.relative_index / 100 - 1
                        )

                        expected_benchmark = (
                            last.peer_index / 100 - 1
                        )

                        if not np.isclose(
                            expected_relative,
                            result.relative.relative_return,
                            atol=1e-10,
                            rtol=0,
                        ):

                            reconciliation_violations += 1

                        if not np.isclose(
                            expected_benchmark,
                            result.benchmark.cumulative_return,
                            atol=1e-10,
                            rtol=0,
                        ):

                            reconciliation_violations += 1

                    if set(result.peer_weights) != set(selected):

                        benchmark_violations += 1

                record = {
                    "target": target,
                    "peers": selected,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "status": result.status.value,
                    "accepted": accepted,
                    "common_observations":
                        result.common_observations,
                    "cutoff_violations": cutoff_violations,
                    "scope_violations": scope_violations,
                    "benchmark_violations": benchmark_violations,
                    "reconciliation_violations":
                        reconciliation_violations,
                    "relative_return": (
                        result.relative.relative_return
                        if result.relative
                        else None
                    ),
                    "latency_ms": result.latency_ms,
                }

                records.append(record)

                print(
                    target,
                    ",".join(selected),
                    start.year,
                    result.status.value,
                    f"{result.latency_ms:.2f} ms",
                    sep=" | ",
                )

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    report = {
        "requests": len(records),

        "accepted_requests": sum(
            item["accepted"]
            for item in records
        ),

        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),

        "mean_latency_ms": float(
            np.mean(latencies)
        ),

        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),

        "llm_calls": 0,
    }

    violation_fields = [
        "cutoff_violations",
        "scope_violations",
        "benchmark_violations",
        "reconciliation_violations",
    ]

    for key in violation_fields:

        report[key] = sum(
            item[key]
            for item in records
        )

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        COMPETITOR_OUTPUT_DIR
        / "market_benchmark.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )

    (
        COMPETITOR_OUTPUT_DIR
        / "market_benchmark_records.json"
    ).write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    pd.DataFrame(records).to_csv(
        COMPETITOR_OUTPUT_DIR
        / "market_benchmark_records.csv",
        index=False,
    )

    print("\nMARKET BENCHMARK REPORT")

    print(json.dumps(report, indent=2))

    if (
        report["accepted_requests"] != len(records)
        or any(
            report[key]
            for key in violation_fields
        )
    ):

        raise SystemExit(
            "Market benchmark acceptance failed"
        )


if __name__ == "__main__":

    main()
