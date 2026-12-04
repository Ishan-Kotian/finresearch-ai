import json
import time

from collections import Counter
from pathlib import Path

import pandas as pd

from financial.fiscal_calendar import (
    FinancialFiscalCalendar,
)

from financial.period_resolver import (
    FinancialPeriodResolver,
)


ROOT = Path("data/financial")

INPUT = ROOT / "validated_facts.parquet"


def main():

    started = time.perf_counter()

    facts = pd.read_parquet(INPUT)

    calendar = FinancialFiscalCalendar(facts)

    resolver = FinancialPeriodResolver(calendar)

    records = []

    warnings = Counter()

    for record in facts.to_dict("records"):

        period = resolver.resolve(record)

        warnings.update(period.warnings)

        records.append({

            **record,

            "period_kind": period.period_kind.value,

            "duration_days": period.duration_days,

            "resolved_fiscal_year": period.fiscal_year,

            "resolved_fiscal_quarter":
                period.fiscal_quarter,

            "period_resolution_method":
                period.resolution_method,

            "period_warnings":
                json.dumps(period.warnings),
        })

    result = pd.DataFrame(records)

    for column in [
        "duration_days",
        "resolved_fiscal_year",
        "resolved_fiscal_quarter",
    ]:

        result[column] = result[column].astype("Int64")

    resolved = result[
        result["resolved_fiscal_year"].notna()
    ]

    unresolved = result[
        result["resolved_fiscal_year"].isna()
    ]

    historical = resolved[
        resolved["resolved_fiscal_year"]
        != resolved["fiscal_year"]
    ]

    distribution = pd.crosstab(
        result["ticker"],
        result["period_kind"],
    )

    report = {

        "total_records": len(result),

        "resolved_records": len(resolved),

        "unresolved_records": len(unresolved),

        "resolution_rate": (
            len(resolved) / len(result)
            if len(result)
            else None
        ),

        "quarter_resolved_records": int(
            result["resolved_fiscal_quarter"]
            .notna().sum()
        ),

        "historical_comparative_records":
            len(historical),

        "period_distribution":
            result["period_kind"]
            .value_counts().to_dict(),

        "fiscal_years": {
            ticker: calendar.get_available_years(ticker)
            for ticker in sorted(
                result["ticker"].unique()
            )
        },

        "warnings": dict(warnings),

        "elapsed_seconds": round(
            time.perf_counter() - started,
            4,
        ),
    }

    result.to_parquet(
        ROOT / "period_resolved_facts.parquet",
        index=False,
        engine="pyarrow",
        coerce_timestamps="us",
    )

    unresolved.to_parquet(
        ROOT / "unresolved_period_facts.parquet",
        index=False,
        engine="pyarrow",
        coerce_timestamps="us",
    )

    (ROOT / "fiscal_calendar.json").write_text(
        json.dumps(calendar.export(), indent=2)
    )

    (ROOT / "period_resolution_report.json").write_text(
        json.dumps(report, indent=2)
    )

    distribution.to_csv(
        ROOT / "period_distribution.csv"
    )

    print("\nFINRESEARCH AI — FISCAL PERIOD RESOLUTION")

    print(json.dumps(report, indent=2))

    print("\nPERIOD DISTRIBUTION")

    print(distribution.to_string())

    print("\nFISCAL CALENDARS")

    for ticker, periods in calendar.boundaries.items():

        print(f"\n{ticker}")

        for period in periods:

            print(
                f"FY{period.fiscal_year}: "
                f"{period.start_date} -> "
                f"{period.end_date} "
                f"({period.duration_days} days)"
            )

    print("\nOUTPUT DIRECTORY:", ROOT)


if __name__ == "__main__":

    main()
