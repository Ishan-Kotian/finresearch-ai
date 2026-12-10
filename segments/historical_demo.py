import argparse
import json

from datetime import date
from decimal import Decimal

from segments.store import SegmentFactStore

from segments.taxonomy import TaxonomyRegistry

from segments.historical_engine import (
    HistoricalSegmentEngine,
)

from segments.historical_schemas import (
    HistoricalSegmentRequest,
)

from segments.settings import SEGMENT_OUTPUT_DIR


def json_default(value):

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, date):
        return value.isoformat()

    raise TypeError(type(value).__name__)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--request", required=True)

    parser.add_argument("--registry", required=True)

    args = parser.parse_args()

    with open(args.request) as file:

        request = HistoricalSegmentRequest.model_validate(
            json.load(file)
        )

    registry = TaxonomyRegistry.from_json(
        args.registry
    )

    engine = HistoricalSegmentEngine(
        store=SegmentFactStore.from_parquet(),
        registry=registry,
    )

    result = engine.analyze(request)

    print("\nHISTORICAL SEGMENT INTELLIGENCE")

    print("Status:", result["status"])

    for row in result["segments"]:

        print(
            row["display_name"],
            "| Prior:", row["prior_revenue"],
            "| Current:", row["current_revenue"],
            "| Growth:", row["revenue_growth"],
            "| Contribution:", row["growth_contribution"],
        )

    for warning in result["warnings"]:

        print("Warning:", warning)

    SEGMENT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        SEGMENT_OUTPUT_DIR
        / "latest_historical_segment_analysis.json"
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
