import json
import time

from collections import Counter
from datetime import date

import numpy as np

from risk.settings import (
    SUPPORTED_TICKERS,
    RISK_OUTPUT_DIR,
)

from risk.scenario_engine import (
    FinancialScenarioEngine,
    get_scenario,
)

from risk.scenario_settings import SCENARIO_PRESETS

from risk.scenario_schemas import (
    FinancialScenarioRequest,
)

from risk.scenario_sensitivity import (
    build_sensitivity_matrix,
)


def main():

    engine = FinancialScenarioEngine()

    records = []

    latencies = []

    cutoff_violations = 0

    scope_violations = 0

    calculation_violations = 0

    sensitivity_cells = 0

    started = time.perf_counter()

    for ticker in SUPPORTED_TICKERS:

        for scenario in SCENARIO_PRESETS:

            request = FinancialScenarioRequest(
                ticker=ticker,
                fiscal_year=2025,
                as_of=date(2026, 11, 4),
                assumptions=get_scenario(scenario),
            )

            request_started = time.perf_counter()

            result = engine.analyze(request)

            latency = (
                time.perf_counter() - request_started
            ) * 1000

            latencies.append(latency)

            payload = result.model_dump(mode="json")

            payload["latency_ms"] = latency

            if result.baseline is not None:

                matrix = build_sensitivity_matrix(
                    result.baseline
                )

                sensitivity_cells += len(matrix)

                payload["sensitivity_matrix"] = matrix

            records.append(payload)

            for source in result.evidence:

                if source.ticker != ticker:

                    scope_violations += 1

                if (
                    source.available_date is None
                    or source.available_date > request.as_of
                    or source.observation_date > request.as_of
                ):

                    cutoff_violations += 1

            if result.impact is not None:

                impact = result.impact

                if (
                    impact.stressed_revenue
                    - impact.baseline_revenue
                    != impact.revenue_change
                ):

                    calculation_violations += 1

                if (
                    impact.stressed_operating_income
                    - impact.baseline_operating_income
                    != impact.operating_income_change
                ):

                    calculation_violations += 1

            print(
                f"{ticker:6s} | "
                f"{scenario:20s} | "
                f"{result.status:12s} | "
                f"{latency:.2f} ms",
                flush=True,
            )

    report = {
        "total_requests": len(records),
        "companies": len(SUPPORTED_TICKERS),
        "scenarios": len(SCENARIO_PRESETS),
        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),
        "accepted_simulations": sum(
            item["impact"] is not None
            for item in records
        ),
        "sensitivity_cells": sensitivity_cells,
        "cutoff_violations": cutoff_violations,
        "scope_violations": scope_violations,
        "calculation_violations": calculation_violations,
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

    for filename, payload in [
        ("scenario_benchmark.json", report),
        ("scenario_benchmark_records.json", records),
    ]:

        (
            RISK_OUTPUT_DIR / filename
        ).write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            )
        )

    print("\nSCENARIO BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        cutoff_violations
        or scope_violations
        or calculation_violations
        or report["accepted_simulations"] == 0
        or any(
            item["status"] in {"blocked", "failed"}
            for item in records
        )
    ):

        raise SystemExit(
            "Scenario benchmark failed"
        )


if __name__ == "__main__":

    main()
