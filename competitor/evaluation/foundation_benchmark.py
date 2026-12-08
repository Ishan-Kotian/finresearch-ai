import json

from collections import Counter

import numpy as np

from competitor.settings import (
    SUPPORTED_TICKERS,
    COMPETITOR_OUTPUT_DIR,
)

from competitor.registry import (
    audit_registry,
    get_company,
    get_relationship,
)

from competitor.metric_registry import (
    audit_metrics,
)

from competitor.schemas import (
    PeerDiscoveryRequest,
)

from competitor.peer_engine import (
    PeerDiscoveryEngine,
)

from competitor.taxonomy import (
    RelationshipType as R,
)


CONFIGURATIONS = [
    ("direct", (R.DIRECT,), 4),

    (
        "competitive",
        (R.DIRECT, R.PARTIAL),
        4,
    ),

    ("extended", tuple(R), 4),

    ("top_one", tuple(R), 1),
]


EXPECTED_COUNTS = {
    "direct": {
        "NVDA": 1,
        "AMD": 1,
        "MSFT": 1,
        "GOOGL": 1,
        "AAPL": 0,
    },

    "competitive": {
        "NVDA": 1,
        "AMD": 1,
        "MSFT": 2,
        "GOOGL": 2,
        "AAPL": 2,
    },

    "extended": {
        ticker: 4
        for ticker in SUPPORTED_TICKERS
    },

    "top_one": {
        ticker: 1
        for ticker in SUPPORTED_TICKERS
    },
}


def main():

    engine = PeerDiscoveryEngine()

    records = []

    for ticker in SUPPORTED_TICKERS:

        for name, relationships, top_k in (
            CONFIGURATIONS
        ):

            request = PeerDiscoveryRequest(
                ticker=ticker,
                relationship_types=relationships,
                top_k=top_k,
            )

            result = engine.discover(request)

            expected_count = EXPECTED_COUNTS[
                name
            ][ticker]

            scope_violations = 0

            relationship_violations = 0

            similarity_violations = 0

            for peer in result.peers:

                if (
                    peer.ticker == ticker
                    or peer.ticker not in request.allowed_tickers
                ):
                    scope_violations += 1

                actual_relationship = (
                    get_relationship(
                        ticker,
                        peer.ticker,
                    ).relationship
                )

                if (
                    peer.relationship != actual_relationship
                    or peer.relationship not in relationships
                ):
                    relationship_violations += 1

                first = get_company(ticker).domains

                second = get_company(peer.ticker).domains

                expected_score = (
                    len(first & second)
                    / len(first | second)
                )

                if (
                    abs(
                        peer.overlap_score
                        - expected_score
                    ) > 1e-12
                    or set(peer.shared_domains)
                    != first & second
                ):
                    similarity_violations += 1

            records.append({
                "ticker": ticker,
                "configuration": name,
                "status": result.status,
                "expected_count": expected_count,
                "actual_count": len(result.peers),
                "correct_count": (
                    expected_count == len(result.peers)
                ),
                "scope_violations": scope_violations,
                "relationship_violations":
                    relationship_violations,
                "similarity_violations":
                    similarity_violations,
                "latency_ms": result.latency_ms,
                "response": result.model_dump(
                    mode="json"
                ),
            })

            print(
                f"{ticker:6s} | "
                f"{name:12s} | "
                f"{len(result.peers)} peers | "
                f"{result.latency_ms:.3f} ms"
            )

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    report = {
        "registry": audit_registry(),
        "metrics": audit_metrics(),
        "total_requests": len(records),
        "correct_peer_count": sum(
            item["correct_count"]
            for item in records
        ),
        "status_distribution": dict(
            Counter(
                item["status"]
                for item in records
            )
        ),
        "scope_violations": sum(
            item["scope_violations"]
            for item in records
        ),
        "relationship_violations": sum(
            item["relationship_violations"]
            for item in records
        ),
        "similarity_violations": sum(
            item["similarity_violations"]
            for item in records
        ),
        "mean_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "llm_calls": 0,
    }

    COMPETITOR_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, payload in [
        (
            "foundation_benchmark.json",
            report,
        ),
        (
            "foundation_records.json",
            records,
        ),
    ]:

        (
            COMPETITOR_OUTPUT_DIR / filename
        ).write_text(
            json.dumps(
                payload,
                indent=2,
                allow_nan=False,
            )
        )

    print("\nFOUNDATION BENCHMARK")

    print(json.dumps(report, indent=2))

    if (
        report["correct_peer_count"] != len(records)
        or report["scope_violations"]
        or report["relationship_violations"]
        or report["similarity_violations"]
    ):

        raise SystemExit(
            "Competitor foundation benchmark failed"
        )


if __name__ == "__main__":

    main()
