import argparse
import json

from pathlib import Path

from competitor.unified_engine import UnifiedCompetitorEngine

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
)

from segments.taxonomy import TaxonomyRegistry


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--request", required=True)

    parser.add_argument("--registry")

    args = parser.parse_args()

    request = UnifiedCompetitorRequest.model_validate_json(
        Path(args.request).read_text()
    )

    registry = None

    if args.registry:

        registry = TaxonomyRegistry.from_json(
            args.registry
        )

    engine = UnifiedCompetitorEngine(
        taxonomy_registry=registry,
    )

    result = engine.analyze(request)

    print("\nUNIFIED COMPETITOR INTELLIGENCE")

    print("-" * 60)

    print("Target:", request.target)

    print("Peers:", ", ".join(request.peers))

    print("As of:", request.as_of)

    print("Overall status:", result.status.value)

    print(
        "Coverage:",
        f"{result.coverage.coverage_ratio:.1%}",
    )

    print("-" * 60)

    for item in result.results:

        print(
            item.domain.value,
            "|",
            item.status.value,
            "|",
            f"{item.latency_ms:.2f} ms",
        )

        for warning in item.warnings:

            print("  Warning:", warning)

    output = Path(
        "data/competitor_intelligence/"
        "latest_unified_competitor.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("-" * 60)

    print("Total latency:", result.total_latency_ms)

    print("Saved:", output)


if __name__ == "__main__":
    main()
