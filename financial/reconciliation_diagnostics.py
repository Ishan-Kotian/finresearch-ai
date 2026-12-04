import json

from decimal import Decimal
from pathlib import Path
from collections import Counter


ROOT = Path("data/financial")


def main():

    records = json.loads(
        (ROOT / "financial_reconciliation_mismatches.json")
        .read_text()
    )

    diagnostics = []

    for record in records:

        annual = Decimal(record["annual_value"])
        quarterly = Decimal(record["quarterly_sum"])

        difference = annual - quarterly

        print("\n" + "=" * 75)

        print(
            record["ticker"],
            "FY" + str(record["fiscal_year"]),
            record["metric"],
        )

        print(f"Annual value:   {annual:,.2f}")
        print(f"Quarterly sum:  {quarterly:,.2f}")
        print(f"Difference:     {difference:,.2f}")

        print(
            "Quarterly values:",
            record["quarterly_values"],
        )

        print("Warnings:", record["warnings"])

        print("\nSOURCE DISCLOSURES")

        for source in record["sources"]:

            print(
                source.get("start_date"),
                source.get("end_date"),
                source.get("value"),
                source.get("filed_date"),
                source.get("accession"),
            )

            print(source.get("source_url"))

        diagnostics.append({

            "ticker": record["ticker"],

            "fiscal_year": record["fiscal_year"],

            "metric": record["metric"],

            "annual_value": str(annual),

            "quarterly_sum": str(quarterly),

            "difference": str(difference),

            "warnings": record["warnings"],

            "sources": record["sources"],
        })

    report = {

        "total_mismatches": len(records),

        "company_distribution": dict(
            Counter(
                item["ticker"]
                for item in records
            )
        ),

        "diagnostics": diagnostics,
    }

    (ROOT / "reconciliation_diagnostics.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nTOTAL MISMATCHES:", len(records))


if __name__ == "__main__":

    main()
