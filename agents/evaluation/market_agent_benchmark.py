import json
import time

from datetime import date
from pathlib import Path
from collections import Counter

import numpy as np

from agents.market_schemas import (
    MarketResearchRequest,
)

from agents.nodes.market_analyst import (
    MarketIntelligenceAgent,
)


CASES = [
    ("Show NVDA historical prices in 2025",
     ["NVDA"], "get_market_history"),

    ("Calculate MSFT returns in 2024",
     ["MSFT"], "calculate_market_performance"),

    ("Calculate AMD volatility in 2025",
     ["AMD"], "calculate_market_performance"),

    ("Calculate AAPL RSI in 2025",
     ["AAPL"], "get_technical_indicators"),

    ("Calculate GOOGL MACD in 2026 YTD",
     ["GOOGL"], "get_technical_indicators"),

    ("Compare NVDA and AMD returns in 2024",
     ["NVDA", "AMD"], "compare_market_performance"),

    ("Compare MSFT and AAPL performance in 2025",
     ["MSFT", "AAPL"], "compare_market_performance"),

    ("Calculate NVDA and AMD correlation in 2025",
     ["NVDA", "AMD"], "calculate_correlation_matrix"),

    ("Calculate AAPL and GOOGL covariance in 2024",
     ["AAPL", "GOOGL"], "calculate_correlation_matrix"),

    ("Analyze NVDA and AMD portfolio risk in 2025",
     ["NVDA", "AMD"], "analyze_portfolio_risk"),

    ("Analyze MSFT and AAPL diversification in 2024",
     ["MSFT", "AAPL"], "analyze_portfolio_risk"),

    ("Calculate NVDA beta against MSFT in 2025",
     ["NVDA", "MSFT"], "calculate_relative_performance"),

    ("Calculate AMD tracking error against NVDA in 2024",
     ["AMD", "NVDA"], "calculate_relative_performance"),

    ("Calculate GOOGL returns in last 90 days",
     ["GOOGL"], "calculate_market_performance"),
]


def main():

    agent = MarketIntelligenceAgent()

    records = []

    started = time.perf_counter()

    for question, tickers, expected in CASES:

        response = agent.research(
            MarketResearchRequest(
                question=question,
                tickers=tickers,
                as_of=date(2026, 11, 4),
            )
        )

        record = response.model_dump(mode="json")

        record["expected_tool"] = expected

        record["correct_tool"] = (
            response.selected_tool == expected
        )

        records.append(record)

        print(
            f"{expected} | "
            f"{response.status.value} | "
            f"{response.telemetry.total_latency_ms:.2f} ms"
        )

    total = len(records)

    accepted = sum(
        item["status"] in {"success", "partial"}
        and bool(item["execution"])
        and bool(item["execution"]["data"])
        for item in records
    )

    correct = sum(
        item["correct_tool"]
        for item in records
    )

    latencies = [
        item["telemetry"]["total_latency_ms"]
        for item in records
    ]

    cutoff_mismatches = sum(
        item["arguments"].get("as_of")
        != "2026-11-04"
        for item in records
        if item["status"] in {"success", "partial"}
    )

    report = {
        "total_requests": total,
        "accepted_requests": accepted,
        "execution_rate": accepted / total,
        "correct_tool_selections": correct,
        "tool_selection_accuracy": correct / total,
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
        "argument_cutoff_mismatches": cutoff_mismatches,
        "total_model_calls": sum(
            item["telemetry"]["model_calls"]
            for item in records
        ),
        "elapsed_seconds": round(
            time.perf_counter() - started, 4
        ),
    }

    output = Path("data/agents")

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "market_agent_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    (
        output / "market_agent_benchmark_records.json"
    ).write_text(
        json.dumps(records, indent=2, allow_nan=False)
    )

    print("\nMARKET INTELLIGENCE AGENT BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        accepted != total
        or correct != total
        or cutoff_mismatches
        or report["total_model_calls"]
    ):

        raise SystemExit("Agent benchmark failed")


if __name__ == "__main__":
    main()
