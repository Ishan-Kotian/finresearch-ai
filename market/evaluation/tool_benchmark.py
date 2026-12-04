import json
import time

from pathlib import Path
from collections import Counter

import numpy as np

from market.tools.factory import build_market_tool_registry


PERIODS = {
    "2023": ("2023-01-01", "2023-12-31"),
    "2024": ("2024-01-01", "2024-12-31"),
    "2025": ("2025-01-01", "2025-12-31"),
    "2026_YTD": ("2026-01-01", "2026-11-04"),
}

AS_OF = "2026-11-04"

SINGLE_TOOLS = {
    "get_market_history",
    "calculate_market_performance",
    "get_technical_indicators",
}


def main():

    registry = build_market_tool_registry()

    records = []

    started = time.perf_counter()

    for tool in registry.tools:

        for period, (start, end) in PERIODS.items():

            arguments = {
                "start_date": start,
                "end_date": end,
                "as_of": AS_OF,
                "price_type": "adj_close",
            }

            if tool in SINGLE_TOOLS:

                arguments["ticker"] = "NVDA"

            else:

                arguments["tickers"] = [
                    "NVDA",
                    "AMD",
                    "MSFT",
                ]

            if tool == "calculate_relative_performance":

                arguments["benchmark_ticker"] = "MSFT"

            result = registry.execute(tool, arguments)

            record = result.model_dump(mode="json")

            record["period"] = period

            record["arguments"] = arguments

            json.dumps(record, allow_nan=False)

            records.append(record)

            print(
                f"{tool} | {period} | "
                f"{result.status.value} | "
                f"{result.latency_ms:.2f} ms"
            )

    latencies = [
        record["latency_ms"]
        for record in records
    ]

    statuses = Counter(
        record["status"]
        for record in records
    )

    accepted = sum(
        record["status"] in {"success", "partial"}
        and bool(record["data"])
        for record in records
    )

    report = {
        "total_tools": len(registry.tools),
        "total_requests": len(records),
        "status_distribution": dict(statuses),
        "requests_with_data": accepted,
        "execution_rate": accepted / len(records),
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 4
        ),
    }

    output = Path("data/market/evaluation")

    output.mkdir(parents=True, exist_ok=True)

    (output / "tool_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    (output / "tool_benchmark_records.json").write_text(
        json.dumps(records, indent=2, allow_nan=False)
    )

    print("\nFINRESEARCH AI — MARKET TOOL BENCHMARK")

    print(json.dumps(report, indent=2))

    if accepted != len(records):

        raise SystemExit(
            "Benchmark contains unsuccessful requests"
        )


if __name__ == "__main__":

    main()
