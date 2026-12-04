import pandas as pd

from pathlib import Path


DATA_PATH = Path(
    "data/staging/financial_facts.parquet"
)


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_parquet(DATA_PATH)

    print("\n" + "=" * 70)
    print("FINRESEARCH AI — FINANCIAL DATA AUDIT")
    print("=" * 70)

    print("\nTOTAL RECORDS:", len(df))

    print("\nCOLUMNS:")
    print(df.columns.tolist())

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nCOMPANY DISTRIBUTION:")
    print(df["ticker"].value_counts().to_string())

    print("\nFINANCIAL METRICS:")
    print(df["metric"].value_counts().to_string())

    print("\nXBRL CONCEPTS:")
    print(
        df.groupby(
            ["metric", "xbrl_concept"]
        ).size().to_string()
    )

    print("\nREPORTING UNITS:")
    print(df["unit"].value_counts().to_string())

    print("\nFISCAL PERIODS:")
    print(
        df["fiscal_period"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nFILING TYPES:")
    print(df["form"].value_counts().to_string())

    print("\nNULL VALUES:")
    print(df.isna().sum().to_string())

    print("\nEXACT DUPLICATES:")
    print(df.duplicated().sum())

    print("\nMETRIC COVERAGE BY COMPANY:")

    print(
        pd.crosstab(
            df["metric"],
            df["ticker"],
        ).to_string()
    )

    print("\nSAMPLE FINANCIAL RECORDS:")

    print(
        df.head(5).to_string(index=False)
    )

    print("\nANNUAL FILING SAMPLE:")

    annual = df[
        df["form"].isin(["10-K", "10-K/A"])
    ]

    print(
        annual[
            [
                "ticker",
                "metric",
                "value",
                "unit",
                "start_date",
                "end_date",
                "fiscal_year",
                "fiscal_period",
                "filed_date",
            ]
        ].head(15).to_string(index=False)
    )


if __name__ == "__main__":

    main()
