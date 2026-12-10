import argparse
import json

from datetime import date
from decimal import Decimal

import pandas as pd

from segments.engine import SegmentIntelligenceEngine

from segments.schemas import SegmentRequest

from segments.settings import SEGMENT_OUTPUT_DIR


def json_default(value):

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, date):
        return value.isoformat()

    raise TypeError(
        f"Unsupported value: {type(value).__name__}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--ticker", required=True)

    parser.add_argument("--axis", required=True)

    parser.add_argument(
        "--members",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--revenue-concept",
        default=(
            "RevenueFromContractWithCustomerExcludingAssessedTax"
        ),
    )

    args = parser.parse_args()

    request = SegmentRequest(
        ticker=args.ticker.upper(),
        axis=args.axis,
        members=args.members,
        start_date=args.start_date,
        end_date=args.end_date,
        as_of=args.as_of,
        revenue_concept=args.revenue_concept,
    )

    result = SegmentIntelligenceEngine().analyze(
        request
    )

    print("\nBUSINESS SEGMENT INTELLIGENCE")

    print("Status:", result["status"])

    if result["segments"]:

        print(
            pd.DataFrame(
                result["segments"]
            ).to_string(index=False)
        )

        print("\nRECONCILIATION")

        print(result["reconciliation"])

        print("\nCONCENTRATION")

        print(result["concentration"])

    for warning in result["warnings"]:

        print("Warning:", warning)

    SEGMENT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        SEGMENT_OUTPUT_DIR
        / "latest_segment_analysis.json"
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
            default=json_default,
            allow_nan=False,
        )
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
