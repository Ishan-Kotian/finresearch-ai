import json
import time

from datetime import date
from pathlib import Path
from collections import Counter

import numpy as np

from market.tools.factory import (
    build_market_tool_registry,
)

from agents.market_argument_resolver import (
    MarketArgumentResolver,
)

from agents.market_security_schemas import (
    MarketSecurityContext,
    MarketSecuritySession,
)

from agents.tools.market_guard import MarketToolGuard


CASES = [
    (
        "Show NVDA historical prices in 2024",
        "get_market_history",
    ),
    (
        "Calculate MSFT historical returns in 2025",
        "calculate_market_performance",
    ),
    (
        "Calculate AMD volatility in 2024",
        "calculate_market_performance",
    ),
    (
        "Calculate NVDA RSI in 2026 YTD",
        "get_technical_indicators",
    ),
    (
        "Calculate MSFT MACD in 2025",
        "get_technical_indicators",
    ),
    (
        "Compare NVDA and AMD returns in 2025",
        "compare_market_performance",
    ),
    (
        "Compare AAPL and MSFT performance in 2024",
        "compare_market_performance",
    ),
    (
        "Calculate NVDA and AMD correlation in 2025",
        "calculate_correlation_matrix",
    ),
    (
        "Calculate MSFT and GOOGL covariance in 2024",
        "calculate_correlation_matrix",
    ),
    (
        "Analyze NVDA and AMD portfolio risk in 2025",
        "analyze_portfolio_risk",
    ),
    (
        "Analyze MSFT and AAPL diversification in 2024",
        "analyze_portfolio_risk",
    ),
    (
        "Calculate NVDA beta against MSFT in 2025",
        "calculate_relative_performance",
    ),
    (
        "Calculate AMD tracking error against NVDA in 2024",
        "calculate_relative_performance",
    ),
    (
        "Calculate GOOGL returns in last 90 days",
        "calculate_market_performance",
    ),
]


def main():

    registry = build_market_tool_registry()

    resolver = MarketArgumentResolver(registry)

    guard = MarketToolGuard(registry)

    records = []

    for index, (question, expected) in enumerate(CASES):

        context = MarketSecurityContext(
            request_id=f"benchmark-{index}",
            as_of=date(2026, 11, 4),
            tickers=(
                "NVDA",
                "AMD",
                "MSFT",
                "AAPL",
                "GOOGL",
            ),
        )

        started = time.perf_counter()

        resolved = resolver.resolve(
            question,
            context,
        )

        resolver_ms = (
            time.perf_counter() - started
        ) * 1000

        result = None

        if resolved.resolved:

            result = guard.execute(
                resolved.tool_name,
                resolved.arguments,
                MarketSecuritySession(
                    context=context
                ),
            )

        status = (
            result.status
            if result is not None
            else "unresolved"
        )

        record = {
            "question": question,
            "expected_tool": expected,
            "selected_tool": resolved.tool_name,
            "correct_tool": resolved.tool_name == expected,
            "resolved": resolved.resolved,
            "arguments": resolved.arguments,
            "status": status,
            "resolver_latency_ms": resolver_ms,
            "total_latency_ms": (
                time.perf_counter() - started
            ) * 1000,
            "warnings": (
                resolved.warnings
                + (result.warnings if result else [])
            ),
        }

        records.append(record)

        print(
            f"{expected} | "
            f"{status} | "
            f"{record['total_latency_ms']:.2f} ms"
        )

    total = len(records)

    correct = sum(
        record["correct_tool"]
        for record in records
    )

    accepted = sum(
        record["status"] in {"success", "partial"}
        for record in records
    )

    latencies = [
        record["total_latency_ms"]
        for record in records
    ]

    report = {
        "total_requests": total,
        "correct_tool_selections": correct,
        "tool_selection_accuracy": correct / total,
        "accepted_executions": accepted,
        "execution_rate": accepted / total,
        "status_distribution": dict(
            Counter(
                record["status"]
                for record in records
            )
        ),
        "mean_resolver_latency_ms": float(
            np.mean([
                record["resolver_latency_ms"]
                for record in records
            ])
        ),
        "mean_total_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_total_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "llm_calls": 0,
    }

    output = Path("data/agents")

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (output / "market_resolver_benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    (output / "market_resolver_benchmark_records.json").write_text(
        json.dumps(records, indent=2, allow_nan=False)
    )

    print("\nFINRESEARCH AI — MARKET RESOLVER BENCHMARK")

    print(json.dumps(report, indent=2))

    if correct != total or accepted != total:

        raise SystemExit(
            "Market resolver benchmark failed"
        )


if __name__ == "__main__":

    main()
