import json
import time

from collections import Counter

import numpy as np
import pandas as pd

from market.comparison_engine import (
    MarketComparisonEngine,
)

from market.comparison_schemas import (
    MarketComparisonRequest,
)

from market.settings import MARKET_OUTPUT_DIR


UNIVERSES = {

    "ALL_COMPANIES": [
        "NVDA", "MSFT", "AAPL", "GOOGL", "AMD"
    ],

    "SEMICONDUCTORS": [
        "NVDA", "AMD"
    ],

    "LARGE_CAP_TECH": [
        "MSFT", "AAPL", "GOOGL"
    ],

    "AI_INFRASTRUCTURE": [
        "NVDA", "MSFT", "AMD"
    ],
}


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

    engine = MarketComparisonEngine()

    records = []

    portfolio_rows = []

    statuses = Counter()

    latencies = []

    cutoff_violations = 0

    scope_violations = 0

    attribution_violations = 0

    covariance_violations = 0

    nonfinite_metrics = 0

    started = time.perf_counter()

    def count_nonfinite(value):

        if isinstance(value, dict):

            return sum(
                count_nonfinite(item)
                for item in value.values()
            )

        if isinstance(value, list):

            return sum(
                count_nonfinite(item)
                for item in value
            )

        if isinstance(value, float):

            return int(
                not np.isfinite(value)
            )

        return 0

    for universe, tickers in UNIVERSES.items():

        for period, dates in PERIODS.items():

            request = MarketComparisonRequest(

                tickers=tickers,

                start_date=dates[0],

                end_date=dates[1],

                as_of=dates[1],

                benchmark_ticker=(
                    "MSFT"
                    if "MSFT" in tickers
                    else tickers[0]
                ),
            )

            result = engine.analyze(request)

            record = result.model_dump(
                mode="json"
            )

            records.append({

                "universe": universe,

                "period": period,

                "response": record,
            })

            nonfinite_metrics += count_nonfinite(
                result.model_dump()
            )

            statuses[result.status.value] += 1

            latencies.append(result.latency_ms)

            if (

                result.last_observation

                and result.last_observation
                > request.as_of
            ):

                cutoff_violations += 1

            if result.portfolio:

                if set(
                    result.portfolio.weights
                ) != set(tickers):

                    scope_violations += 1

                contributions = (

                    result.portfolio
                    .percentage_risk_contributions
                )

                if contributions and not np.isclose(

                    sum(contributions.values()),

                    1.0,

                    atol=1e-8,
                ):

                    attribution_violations += 1

                matrix = pd.DataFrame(
                    result.covariance_matrix
                ).loc[tickers, tickers]

                if (

                    not np.allclose(
                        matrix,
                        matrix.T,
                    )

                    or np.linalg.eigvalsh(
                        matrix
                    ).min() < -1e-10
                ):

                    covariance_violations += 1

                portfolio_rows.append({

                    "universe": universe,

                    "period": period,

                    "observations": (
                        result.common_observations
                    ),

                    "cumulative_return": (
                        result.portfolio.cumulative_return
                    ),

                    "annualized_volatility": (
                        result.portfolio
                        .annualized_volatility
                    ),

                    "sharpe_ratio": (
                        result.portfolio.sharpe_ratio
                    ),

                    "maximum_drawdown": (
                        result.portfolio.maximum_drawdown
                    ),

                    "diversification_ratio": (
                        result.portfolio
                        .diversification_ratio
                    ),
                })

            print(

                universe,

                "|", period,

                "|", result.status.value,

                "| observations:",

                result.common_observations,

                "| latency:",

                round(result.latency_ms, 2),

                "ms",
            )

    report = {

        "total_requests": len(records),

        "status_distribution": dict(statuses),

        "requests_with_portfolios": len(
            portfolio_rows
        ),

        "cutoff_violations": cutoff_violations,

        "scope_violations": scope_violations,

        "attribution_violations": (
            attribution_violations
        ),

        "covariance_violations": (
            covariance_violations
        ),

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
        / "comparison_benchmark.json"
    ).write_text(
        json.dumps(report, indent=2)
    )

    (
        MARKET_OUTPUT_DIR
        / "comparison_benchmark_records.json"
    ).write_text(
        json.dumps(
            records,
            indent=2,
            allow_nan=False,
        )
    )

    frame = pd.DataFrame(portfolio_rows)

    frame.to_csv(

        MARKET_OUTPUT_DIR
        / "portfolio_performance.csv",

        index=False,
    )

    print(
        "\nFINRESEARCH AI — COMPARISON BENCHMARK"
    )

    print(json.dumps(report, indent=2))

    print("\nPORTFOLIO PERFORMANCE")

    print(
        frame.round(4).to_string(index=False)
    )


if __name__ == "__main__":

    main()
