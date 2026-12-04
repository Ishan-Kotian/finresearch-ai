import json

from collections import Counter
from pathlib import Path

import pandas as pd

from financial.metric_registry import (
    METRIC_REGISTRY,
    list_metrics,
)

from financial.fact_validation import (
    validate_dataframe,
)


INPUT = Path(
    "data/staging/financial_facts.parquet"
)

OUTPUT = Path(
    "data/financial"
)


def main():

    df = pd.read_parquet(INPUT)

    valid, rejected = validate_dataframe(df)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    coverage = pd.crosstab(
        valid["metric"],
        valid["ticker"],
    ).reindex(
        index=sorted(METRIC_REGISTRY),
        columns=sorted(df["ticker"].unique()),
        fill_value=0,
    )

    missing_metrics = []

    for metric in coverage.index:

        for ticker in coverage.columns:

            if coverage.loc[metric, ticker] == 0:

                missing_metrics.append({
                    "ticker": ticker,
                    "metric": metric,
                })

    errors = Counter()

    for row in rejected.to_dict("records"):

        errors.update(
            row["validation_errors"]
        )

    report = {

        "total_records": len(df),

        "valid_records": len(valid),

        "rejected_records": len(rejected),

        "validation_rate": (
            len(valid) / len(df)
            if len(df)
            else None
        ),

        "registered_metrics": len(METRIC_REGISTRY),

        "registered_concepts": sum(
            len(metric.concepts)
            for metric in list_metrics()
        ),

        "missing_company_metrics": missing_metrics,

        "validation_errors": dict(errors),

        "coverage": coverage.to_dict(),
    }

    valid.to_parquet(
        OUTPUT / "validated_facts.parquet",
        index=False,
        engine="pyarrow",
        coerce_timestamps="us",
    )

    rejected.to_json(
        OUTPUT / "quarantined_facts.jsonl",
        orient="records",
        lines=True,
        date_format="iso",
    )

    coverage.to_csv(
        OUTPUT / "metric_coverage.csv"
    )

    (
        OUTPUT / "metric_registry.json"
    ).write_text(
        json.dumps(
            {
                metric: definition.model_dump(
                    mode="json"
                )
                for metric, definition
                in METRIC_REGISTRY.items()
            },
            indent=2,
        )
    )

    (
        OUTPUT / "registry_audit.json"
    ).write_text(
        json.dumps(report, indent=2)
    )

    print("\nFINRESEARCH AI — METRIC REGISTRY AUDIT")

    print(json.dumps(report, indent=2))

    print("\nMETRIC COVERAGE")

    print(coverage.to_string())

    print("\nOUTPUT DIRECTORY:", OUTPUT)


if __name__ == "__main__":

    main()
