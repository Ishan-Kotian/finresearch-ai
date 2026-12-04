import json
import time

from collections import Counter
from pathlib import Path

import numpy as np

from financial.statement_engine import (
    FinancialStatementEngine,
)

from financial.statement_schemas import (
    FinancialStatementRequest,
)


ROOT = Path("data/financial")


def main():

    started = time.perf_counter()

    engine = FinancialStatementEngine()

    cutoff = engine.store.facts["filed_date"].max()

    calendar = json.loads(
        (ROOT / "fiscal_calendar.json").read_text()
    )

    records = []

    latencies = []

    missing_metrics = Counter()

    unavailable_derived = Counter()

    derived_coverage = Counter()

    future_violations = 0

    total_metrics = 0

    available_metrics = 0

    complete_statements = 0

    for ticker, periods in calendar.items():

        for period in periods:

            result = engine.reconstruct(

                FinancialStatementRequest(

                    ticker=ticker,

                    start_date=period["start_date"],

                    end_date=period["end_date"],

                    as_of=cutoff,
                )
            )

            total_metrics += result.total_metrics

            available_metrics += result.available_metrics

            if result.coverage_rate == 1:

                complete_statements += 1

            missing_metrics.update(
                result.missing_metrics
            )

            latencies.append(result.latency_ms)

            items = (

                result.income_statement

                + result.balance_sheet

                + result.cash_flow_statement
            )

            for item in items:

                if (
                    item.source
                    and item.source.filed_date > cutoff
                ):

                    future_violations += 1

            for metric in result.derived_metrics:

                if metric.value is None:

                    unavailable_derived[metric.metric] += 1

                else:

                    derived_coverage[metric.metric] += 1

                for source in metric.sources:

                    if source.filed_date > cutoff:

                        future_violations += 1

            records.append({

                "fiscal_year": period["fiscal_year"],

                **result.model_dump(mode="json"),
            })

            print(

                ticker,

                f"FY{period['fiscal_year']}",

                f"{result.available_metrics}/"
                f"{result.total_metrics}",

                f"{result.latency_ms:.2f} ms",
            )

    report = {

        "as_of": cutoff.isoformat(),

        "companies": len(calendar),

        "total_statements": len(records),

        "complete_registered_statements":
            complete_statements,

        "partial_registered_statements":
            len(records) - complete_statements,

        "requested_financial_metrics":
            total_metrics,

        "available_financial_metrics":
            available_metrics,

        "financial_metric_coverage": (
            available_metrics / total_metrics
            if total_metrics
            else None
        ),

        "missing_metrics": dict(missing_metrics),

        "derived_metric_coverage":
            dict(derived_coverage),

        "unavailable_derived_metrics":
            dict(unavailable_derived),

        "future_disclosure_violations":
            future_violations,

        "mean_latency_ms":
            float(np.mean(latencies)),

        "p50_latency_ms":
            float(np.percentile(latencies, 50)),

        "p95_latency_ms":
            float(np.percentile(latencies, 95)),

        "p99_latency_ms":
            float(np.percentile(latencies, 99)),

        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    (ROOT / "statement_benchmark.json").write_text(
        json.dumps(report, indent=2)
    )

    (ROOT / "annual_financial_statements.json").write_text(
        json.dumps(records, indent=2)
    )

    print("\nFINRESEARCH AI — STATEMENT BENCHMARK")

    print(json.dumps(report, indent=2))

    if future_violations:

        raise RuntimeError(
            "Future disclosure integrity violation"
        )


if __name__ == "__main__":

    main()
