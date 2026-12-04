import json
import time

from pathlib import Path
from collections import Counter, defaultdict

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
)

from financial.quarterly_engine import ADDITIVE_METRICS

from financial.quarterly_schemas import (
    QuarterlyFinancialResponse,
)

from financial.statement_schemas import (
    FinancialStatementResponse,
)

from financial.reconciliation_engine import (
    FinancialReconciliationEngine,
)


ROOT = Path("data/financial")


def main():

    started = time.perf_counter()

    store = PointInTimeFinancialStore.from_parquet()

    engine = FinancialReconciliationEngine()

    annual_records = json.loads(
        (ROOT / "annual_financial_statements.json")
        .read_text()
    )

    quarterly_records = json.loads(
        (ROOT / "quarterly_financial_facts.json")
        .read_text()
    )

    groups = defaultdict(list)

    for record in quarterly_records:

        payload = dict(record)

        year = payload.pop("fiscal_year")

        quarter = QuarterlyFinancialResponse.model_validate(
            payload
        )

        key = (
            quarter.request.ticker,
            year,
            quarter.request.metric,
        )

        groups[key].append(quarter)

    records = []

    statuses = Counter()

    company_statuses = defaultdict(Counter)

    metric_statuses = defaultdict(Counter)

    for record in annual_records:

        payload = dict(record)

        year = payload.pop("fiscal_year")

        statement = (
            FinancialStatementResponse.model_validate(
                payload
            )
        )

        request = statement.request

        for metric in sorted(ADDITIVE_METRICS):

            annual = store.retrieve(
                FinancialFactRequest(
                    ticker=request.ticker,
                    metric=metric,
                    start_date=request.start_date,
                    end_date=request.end_date,
                    as_of=request.as_of,
                    policy=request.policy,
                )
            )

            quarters = groups.get(
                (request.ticker, year, metric),
                [],
            )

            result = engine.reconcile(
                year,
                annual,
                quarters,
            )

            status = result.status.value

            statuses[status] += 1

            company_statuses[
                request.ticker
            ][status] += 1

            metric_statuses[metric][status] += 1

            records.append(
                result.model_dump(mode="json")
            )

    comparable = (
        statuses["exact"]
        + statuses["within_tolerance"]
        + statuses["mismatch"]
    )

    reconciled = (
        statuses["exact"]
        + statuses["within_tolerance"]
    )

    report = {

        "total_requests": len(records),

        "comparable_periods": comparable,

        "reconciled_periods": reconciled,

        "status_distribution": dict(statuses),

        "reconciliation_rate": (
            reconciled / comparable
            if comparable else None
        ),

        "overall_reconciliation_coverage": (
            reconciled / len(records)
            if records else None
        ),

        "company_statuses": {
            key: dict(value)
            for key, value in company_statuses.items()
        },

        "metric_statuses": {
            key: dict(value)
            for key, value in metric_statuses.items()
        },

        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    (ROOT / "reconciliation_benchmark.json").write_text(
        json.dumps(report, indent=2)
    )

    (ROOT / "financial_reconciliation.json").write_text(
        json.dumps(records, indent=2)
    )

    mismatches = [
        record
        for record in records
        if record["status"] == "mismatch"
    ]

    (ROOT / "financial_reconciliation_mismatches.json").write_text(
        json.dumps(mismatches, indent=2)
    )

    print("\nFINRESEARCH AI — RECONCILIATION BENCHMARK")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":

    main()
