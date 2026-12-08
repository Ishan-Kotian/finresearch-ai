from datetime import date

from itertools import combinations

import pytest

from pydantic import ValidationError

from competitor.registry import (
    COMPANY_REGISTRY,
    PEER_REGISTRY,
    get_company,
    get_relationship,
    shared_domains,
    audit_registry,
)

from competitor.metric_registry import (
    COMPETITOR_METRICS,
    audit_metrics,
)

from competitor.schemas import (
    PeerDiscoveryRequest,
    PeerDiscoveryResponse,
    FinancialPeerRequest,
)

from competitor.peer_engine import (
    PeerDiscoveryEngine,
    jaccard_similarity,
)

from competitor.taxonomy import (
    RelationshipType,
)

from competitor.settings import SUPPORTED_TICKERS


def test_registry_size():

    assert len(COMPANY_REGISTRY) == 5

    assert len(PEER_REGISTRY) == 10


def test_registry_audit():

    result = audit_registry()

    assert result["companies"] == 5

    assert result["relationships"] == 10


@pytest.mark.parametrize(
    "ticker",
    SUPPORTED_TICKERS,
)
def test_company_profiles(ticker):

    profile = get_company(ticker)

    assert profile.ticker == ticker

    assert profile.domains

    assert profile.provenance == "manual_curated"


@pytest.mark.parametrize(
    "first,second",
    list(combinations(SUPPORTED_TICKERS, 2)),
)
def test_relationship_symmetry(first, second):

    assert get_relationship(
        first,
        second,
    ) == get_relationship(
        second,
        first,
    )


def test_registry_immutable():

    with pytest.raises(TypeError):

        COMPANY_REGISTRY["UNKNOWN"] = None


def test_unknown_company():

    with pytest.raises(ValueError):

        get_company("UNKNOWN")


def test_self_comparison():

    with pytest.raises(ValueError):

        get_relationship("NVDA", "NVDA")


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ({1, 2}, {1, 2}, 1.0),
        ({1}, {2}, 0.0),
        ({1, 2}, {2, 3}, 1 / 3),
        ({1, 2}, {1}, 0.5),
        (set(), {1}, 0.0),
    ],
)
def test_jaccard(first, second, expected):

    assert jaccard_similarity(
        first,
        second,
    ) == pytest.approx(expected)


def test_empty_jaccard():

    with pytest.raises(ValueError):

        jaccard_similarity(set(), set())


def test_nvidia_amd_overlap():

    domains = shared_domains("NVDA", "AMD")

    assert len(domains) == 6


def test_nvidia_direct_peer():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker="NVDA",
        )
    )

    assert result.status == "success"

    assert len(result.peers) == 1

    assert result.peers[0].ticker == "AMD"

    assert result.peers[0].overlap_score == (
        pytest.approx(6 / 7)
    )


def test_microsoft_direct_peer_first():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker="MSFT",
        )
    )

    assert result.peers[0].ticker == "GOOGL"

    assert result.peers[0].relationship == (
        RelationshipType.DIRECT
    )


@pytest.mark.parametrize(
    "ticker",
    SUPPORTED_TICKERS,
)
def test_extended_peer_universe(ticker):

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker=ticker,
            relationship_types=tuple(
                RelationshipType
            ),
        )
    )

    assert len(result.peers) == 4

    assert ticker not in {
        peer.ticker
        for peer in result.peers
    }


def test_scope_restriction():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker="NVDA",
            allowed_tickers=("NVDA", "AMD"),
            relationship_types=tuple(
                RelationshipType
            ),
        )
    )

    assert [
        peer.ticker
        for peer in result.peers
    ] == ["AMD"]


def test_no_eligible_peers():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker="NVDA",
            allowed_tickers=("NVDA",),
        )
    )

    assert result.status == "unavailable"

    assert result.peers == []


def test_top_k():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(
            ticker="MSFT",
            relationship_types=tuple(
                RelationshipType
            ),
            top_k=1,
        )
    )

    assert len(result.peers) == 1


@pytest.mark.parametrize(
    "updates",
    [
        {"ticker": "UNKNOWN"},
        {"allowed_tickers": ["AMD"]},
        {"allowed_tickers": ["NVDA", "NVDA"]},
        {"top_k": 0},
        {"top_k": 5},
        {"relationship_types": []},
        {"relationship_types": ["direct", "direct"]},
    ],
)
def test_invalid_peer_requests(updates):

    payload = {
        "ticker": "NVDA",
    }

    payload.update(updates)

    with pytest.raises(ValidationError):

        PeerDiscoveryRequest.model_validate(
            payload
        )


def test_peer_response_roundtrip():

    result = PeerDiscoveryEngine().discover(
        PeerDiscoveryRequest(ticker="NVDA")
    )

    restored = PeerDiscoveryResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_metric_registry():

    assert len(COMPETITOR_METRICS) == 15

    assert audit_metrics()["metrics"] == 15


def test_rd_intensity_not_ranked():

    assert (
        COMPETITOR_METRICS["rd_intensity"]
        .ranking.value
        == "none"
    )


def test_valid_financial_request():

    request = FinancialPeerRequest(
        tickers=["NVDA", "AMD"],
        fiscal_year=2025,
        as_of=date(2026, 11, 4),
        metrics=[
            "revenue",
            "operating_margin",
        ],
    )

    assert request.fiscal_year == 2025


@pytest.mark.parametrize(
    "updates",
    [
        {"tickers": ["NVDA"]},
        {"tickers": ["NVDA", "NVDA"]},
        {"tickers": ["NVDA", "UNKNOWN"]},
        {"fiscal_year": 2027},
        {"metrics": []},
        {"metrics": ["unknown_metric"]},
        {"metrics": ["revenue", "revenue"]},
    ],
)
def test_invalid_financial_requests(updates):

    payload = {
        "tickers": ["NVDA", "AMD"],
        "fiscal_year": 2025,
        "as_of": date(2026, 11, 4),
        "metrics": ["revenue"],
    }

    payload.update(updates)

    with pytest.raises(ValidationError):

        FinancialPeerRequest.model_validate(
            payload
        )
