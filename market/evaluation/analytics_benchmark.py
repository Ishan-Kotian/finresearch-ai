import json
import time

from collections import Counter

import numpy as np
import pandas as pd

from market.analytics_engine import (
    MarketAnalyticsEngine,
)

from market.analytics_schemas import (
    MarketAnalyticsRequest,
)

from market.settings import (
    MARKET_SUPPORTED_TICKERS,
    MARKET_OUTPUT_DIR,
)


PERIODS = {

    "2024": (
        "2024-01-01",
        "2024-12-31",
    ),

    "2025": (
        "2025-01-01",
        "2025-12-31",
    ),

    "2026_YTD": (
        "2026-01-01",
        "2026-11-04",
    ),

    "FULL_HISTORY": (
        "2020-01-02",
        "2026-11-04",
    ),
}


def main():

    engine = MarketAnalyticsEngine()

    records = []

    rows = []

    latencies = []

    statuses = Counter()

    cutoff_violations = 0

    nonfinite_metrics = 0

    started = time.perf_counter()

    for ticker in MARKET_SUPPORTED_TICKERS:

        for period, dates in PERIODS.items():

            request = MarketAnalyticsRequest(

                ticker=ticker,

                start_date=dates[0],

                end_date=dates[1],

                as_of="2026-11-04",

                risk_free_rate=0,

                confidence_level=0.95,
            )

            result = engine.analyze(request)

            records.append(
                result.model_dump(mode="json")
            )

            statuses[result.status.value] += 1

            latencies.append(
                result.latency_ms
            )

            if (
                result.last_observation
                and result.last_observation > request.as_of
            ):

                cutoff_violations += 1

            if result.metrics:

                metrics = result.metrics.model_dump()

                nonfinite_metrics += sum(

                    not np.isfinite(value)

                    for value in metrics.values()

                    if value is not None
                )

                rows.append({

                    "ticker": ticker,

                    "period": period,

                    "status": result.status.value,

                    "observations": (
                        result.total_observations
                    ),

                    **metrics,
                })

            print(

                ticker,

                "|", period,

                "|", result.status.value,

                "| latency:", round(
                    result.latency_ms,
                    2,
                ),

                "ms",
            )

    report = {

        "total_requests": len(records),

        "status_distribution": dict(statuses),

        "requests_with_metrics": len(rows),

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
        / "analytics_benchmark.json"
    ).write_text(
        json.dumps(report, indent=2)
    )

    (
        MARKET_OUTPUT_DIR
        / "analytics_benchmark_records.json"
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
        / "company_performance.csv",

        index=False,
    )

    print(
        "\nFINRESEARCH AI — MARKET ANALYTICS BENCHMARK"
    )

    print(
        json.dumps(report, indent=2)
    )

    if not frame.empty:

        print("\nCOMPANY PERFORMANCE")

        columns = [

            "ticker",

            "period",

            "cumulative_return",

            "annualized_volatility",

            "sharpe_ratio",

            "maximum_drawdown",

            "historical_var",

            "expected_shortfall",
        ]

        print(

            frame[columns]
            .round(4)
            .to_string(index=False)
        )


if __name__ == "__main__":

    main()
