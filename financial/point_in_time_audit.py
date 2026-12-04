import json
import time

from collections import Counter
from pathlib import Path

from financial.point_in_time import (
    PointInTimeFinancialStore,
)

from financial.point_in_time_schemas import (
    FinancialFactRequest,
    FactStatus,
)

from financial.period_classifier import parse_date


ROOT = Path("data/financial")


def main():

    started = time.perf_counter()

    store = PointInTimeFinancialStore.from_parquet()

    df = store.facts

    keys = [

        "ticker",

        "metric",

        "start_date",

        "end_date",
    ]

    periods = df[keys].drop_duplicates()

    cutoff = df["filed_date"].max()

    statuses = Counter()

    revised = []

    conflicts = []

    records = []

    future_disclosure_violations = 0

    for row in periods.to_dict("records"):

        request = FinancialFactRequest(

            ticker=row["ticker"],

            metric=row["metric"],

            start_date=parse_date(
                row["start_date"]
            ),

            end_date=row["end_date"],

            as_of=cutoff,
        )

        result = store.retrieve(request)

        statuses[result.status.value] += 1

        record = result.model_dump(mode="json")

        records.append(record)

        if result.value_changed:

            revised.append(record)

        if result.status == FactStatus.CONFLICTING:

            conflicts.append(record)

        for version in result.history:

            if version.filed_date > request.as_of:

                future_disclosure_violations += 1

    report = {

        "total_source_records": len(df),

        "unique_financial_periods": len(periods),

        "as_of": cutoff.isoformat(),

        "status_distribution": dict(statuses),

        "periods_with_changed_values": len(revised),

        "conflicting_periods": len(conflicts),

        "future_disclosure_violations":
            future_disclosure_violations,

        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    outputs = {

        "point_in_time_audit.json": report,

        "financial_revision_candidates.json": revised,

        "financial_fact_conflicts.json": conflicts,
    }

    for filename, payload in outputs.items():

        (ROOT / filename).write_text(
            json.dumps(payload, indent=2)
        )

    with (
        ROOT / "financial_fact_history.jsonl"
    ).open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record) + "\n"
            )

    print("\nFINRESEARCH AI — POINT-IN-TIME AUDIT")

    print(json.dumps(report, indent=2))

    if future_disclosure_violations:

        raise RuntimeError(
            "Future disclosure integrity violation"
        )

    print("\nOUTPUT DIRECTORY:", ROOT)


if __name__ == "__main__":

    main()
