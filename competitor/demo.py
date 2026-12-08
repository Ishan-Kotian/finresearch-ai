import argparse

from competitor.registry import audit_registry

from competitor.metric_registry import audit_metrics

from competitor.schemas import PeerDiscoveryRequest

from competitor.peer_engine import PeerDiscoveryEngine

from competitor.settings import (
    SUPPORTED_TICKERS,
    COMPETITOR_OUTPUT_DIR,
)

from competitor.taxonomy import RelationshipType


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ticker",
        required=True,
    )

    parser.add_argument(
        "--scope",
        nargs="+",
        default=list(SUPPORTED_TICKERS),
    )

    parser.add_argument(
        "--all-relationships",
        action="store_true",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    relationships = (
        tuple(RelationshipType)
        if args.all_relationships
        else (
            RelationshipType.DIRECT,
            RelationshipType.PARTIAL,
        )
    )

    request = PeerDiscoveryRequest(
        ticker=args.ticker,
        allowed_tickers=args.scope,
        relationship_types=relationships,
        top_k=args.top_k,
    )

    result = PeerDiscoveryEngine().discover(
        request
    )

    print("\nCOMPETITOR INTELLIGENCE")

    print("Company:", request.ticker)

    print("Status:", result.status)

    print("\nRegistry:", audit_registry())

    print("Metrics:", audit_metrics())

    for index, peer in enumerate(
        result.peers,
        start=1,
    ):

        print(
            f"\n{index}. {peer.company_name} "
            f"({peer.ticker})"
        )

        print(
            "Relationship:",
            peer.relationship.value,
        )

        print(
            "Domain overlap:",
            f"{peer.overlap_score:.2%}",
        )

        print(
            "Shared domains:",
            ", ".join(
                item.value
                for item in peer.shared_domains
            ),
        )

        print("Rationale:", peer.rationale)

    print(
        "\nLatency:",
        round(result.latency_ms, 3),
        "ms",
    )

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        COMPETITOR_OUTPUT_DIR
        / "latest_peer_discovery.json"
    )

    output.write_text(
        result.model_dump_json(indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":

    main()
