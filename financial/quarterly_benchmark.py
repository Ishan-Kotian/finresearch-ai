import json
import time

from collections import Counter
from pathlib import Path

import numpy as np

from financial.quarterly_engine import (
    QuarterlyFinancialEngine,
    ADDITIVE_METRICS,
)

from financial.quarterly_schemas import (
    QuarterlyFinancialRequest,
)

from financial.quarter_discovery import (
    discover_quarters,
)


ROOT = Path("data/financial")


def main():

    started = time.perf_counter()

    engine = QuarterlyFinancialEngine()

    cutoff = engine.store.facts["filed_date"].max()

    quarters = discover_quarters(

        engine.store.facts,

        cutoff,
    )

    records = []

    statuses = Counter()

    metric_coverage = Counter()

    missing_metrics = Counter()

    latencies = []

    future_violations = 0

    for quarter in quarters:

        payload = {

            key: value

            for key, value in quarter.items()

            if key != "fiscal_year"
        }

        for metric in sorted(ADDITIVE_METRICS):

            request = QuarterlyFinancialRequest(

                **payload,

                metric=metric,

                as_of=cutoff,
            )

            result = engine.reconstruct(request)

            statuses[result.status.value] += 1

            latencies.append(result.latency_ms)

            if result.value is not None:

                metric_coverage[metric] += 1

            else:

                missing_metrics[metric] += 1

            for source in result.sources:

                if source.filed_date > cutoff:

                    future_violations += 1

            records.append({

                "fiscal_year": quarter["fiscal_year"],

                **result.model_dump(mode="json"),
            })

    available = (

        statuses["reported"]

        + statuses["derived"]
    )

    report = {

        "as_of": cutoff.isoformat(),

        "discovered_quarters": len(quarters),

        "total_requests": len(records),

        "status_distribution": dict(statuses),

        "available_metrics": available,

        "coverage_rate": (

            available / len(records)

            if records else None
        ),

        "metric_coverage": dict(metric_coverage),

        "missing_metrics": dict(missing_metrics),

        "future_disclosure_violations":
            future_violations,

        "mean_latency_ms": (

            float(np.mean(latencies))

            if latencies else None
        ),

        "p95_latency_ms": (

            float(np.percentile(latencies, 95))

            if latencies else None
        ),

        "elapsed_seconds": round(

            time.perf_counter() - started,

            4,
        ),
    }

    (ROOT / "quarterly_benchmark.json").write_text(

        json.dumps(report, indent=2)
    )

    (ROOT / "quarterly_financial_facts.json").write_text(

        json.dumps(records, indent=2)
    )

    print("\nFINRESEARCH AI — QUARTERLY BENCHMARK")

    print(json.dumps(report, indent=2))

    if future_violations:

        raise RuntimeError(
            "Future disclosure integrity violation"
        )


if __name__ == "__main__":

    main()
