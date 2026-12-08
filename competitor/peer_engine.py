import time

from competitor.registry import (
    get_company,
    get_relationship,
)

from competitor.schemas import (
    PeerDiscoveryRequest,
    PeerDiscoveryResponse,
    PeerMatch,
)

from competitor.taxonomy import (
    RelationshipType,
)


RELATIONSHIP_PRIORITY = {
    RelationshipType.DIRECT: 0,
    RelationshipType.PARTIAL: 1,
    RelationshipType.ECOSYSTEM: 2,
    RelationshipType.CROSS_INDUSTRY: 3,
}


def jaccard_similarity(first, second):

    first = set(first)

    second = set(second)

    union = first | second

    if not union:
        raise ValueError("Empty business domain universe")

    return len(first & second) / len(union)


class PeerDiscoveryEngine:

    def discover(self, request):

        started = time.perf_counter()

        request = PeerDiscoveryRequest.model_validate(
            request.model_dump()
        )

        target = get_company(
            request.ticker
        )

        matches = []

        for ticker in request.allowed_tickers:

            if ticker == target.ticker:
                continue

            candidate = get_company(ticker)

            relation = get_relationship(
                target.ticker,
                candidate.ticker,
            )

            if relation.relationship not in (
                request.relationship_types
            ):
                continue

            shared = sorted(
                target.domains & candidate.domains,
                key=lambda item: item.value,
            )

            similarity = jaccard_similarity(
                target.domains,
                candidate.domains,
            )

            matches.append(
                PeerMatch(
                    ticker=ticker,
                    company_name=candidate.name,
                    relationship=relation.relationship,
                    shared_domains=shared,
                    overlap_score=similarity,
                    rationale=relation.rationale,
                )
            )

        matches.sort(
            key=lambda item: (
                RELATIONSHIP_PRIORITY[
                    item.relationship
                ],
                -item.overlap_score,
                item.ticker,
            )
        )

        matches = matches[:request.top_k]

        return PeerDiscoveryResponse(
            request=request,
            status=(
                "success"
                if matches
                else "unavailable"
            ),
            peers=matches,
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )
