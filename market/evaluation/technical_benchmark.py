import json
import time

from collections import Counter
from datetime import date, timedelta

import numpy as np
import pandas as pd

from market.technical_engine import (
    TechnicalIndicatorEngine,
    INDICATOR_FIELDS,
)

from market.technical_schemas import (
    TechnicalIndicatorRequest,
)

from market.settings import (
    MARKET_SUPPORTED_TICKERS,
    MARKET_OUTPUT_DIR,
)


CUTOFFS = [

    "2023-12-29",

    "2024-12-31",

    "2025-12-31",

    "2026-11-04",
]


def main():

    engine = TechnicalIndicatorEngine()

    records = []

    rows = []

    statuses = Counter()

    latencies = []

    cutoff_violations = 0

    nonfinite_metrics = 0

    started = time.perf_counter()

    for ticker in MARKET_SUPPORTED_TICKERS:

        for cutoff in CUTOFFS:

            end = date.fromisoformat(cutoff)

            start = end - timedelta(days=30)

            request = TechnicalIndicatorRequest(

                ticker=ticker,

                start_date=start,

                end_date=end,

                as_of=end,
            )

            result = engine.analyze(request)

            records.append(
                result.model_dump(mode="json")
            )

            statuses[result.status.value] += 1

            latencies.append(result.latency_ms)

            if result.snapshot:

                snapshot = result.snapshot

                if snapshot.date > end:

                    cutoff_violations += 1

                for name in INDICATOR_FIELDS:

                    value = getattr(snapshot, name)

                    if value is not None:

                        nonfinite_metrics += int(
                            not np.isfinite(value)
                        )

                rows.append({

                    "ticker": ticker,

                    "as_of": cutoff,

                    "status": result.status.value,

                    **snapshot.model_dump(mode="json"),
                })

            print(

                ticker,

                "|", cutoff,

                "|", result.status.value,

                "| indicators:",

                result.available_indicators,

                "| latency:",

                round(result.latency_ms, 2),

                "ms",
            )

    report = {

        "total_requests": len(records),

        "status_distribution": dict(statuses),

        "requests_with_snapshots": len(rows),

        "indicators_per_snapshot": len(
            INDICATOR_FIELDS
        ),

        "total_available_indicators": sum(

            record["available_indicators"]

            for record in records
        ),

        "cutoff_violations": cutoff_violations,

        "nonfinite_metrics": nonfinite_metrics,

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

    MARKET_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        MARKET_OUTPUT_DIR
        / "technical_benchmark.json"
    ).write_text(
        json.dumps(report, indent=2)
    )

    (
        MARKET_OUTPUT_DIR
        / "technical_benchmark_records.json"
    ).write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    frame = pd.DataFrame(rows)

    frame.to_csv(

        MARKET_OUTPUT_DIR
        / "technical_indicator_snapshots.csv",

        index=False,
    )

    print(
        "\nFINRESEARCH AI — TECHNICAL BENCHMARK"
    )

    print(json.dumps(report, indent=2))

    if not frame.empty:

        print("\nLATEST TECHNICAL SNAPSHOTS")

        columns = [

            "ticker",

            "price",

            "sma_20",

            "sma_50",

            "sma_200",

            "rsi_14",

            "macd",

            "atr_14",
        ]

        print(

            frame.loc[
                frame["as_of"] == CUTOFFS[-1],
                columns,
            ]

            .round(4)

            .to_string(index=False)
        )


if __name__ == "__main__":

    main()
