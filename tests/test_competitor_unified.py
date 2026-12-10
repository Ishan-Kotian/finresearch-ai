from datetime import date

import pytest

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
    ResearchDomain,
    UnifiedCoverage,
    DomainResult,
)

from competitor.unified_engine import (
    UnifiedCompetitorEngine,
)

from competitor.taxonomy import CompetitorStatus

from competitor.financial_schemas import (
    FinancialPeerResponse,
)

from competitor.market_schemas import (
    MarketPeerResponse,
)


CUTOFF = date(2026, 11, 4)


def make_request(**overrides):

    arguments = {
        "question": "Compare NVIDIA and AMD.",
        "target": "NVDA",
        "peers": ["AMD"],
        "as_of": CUTOFF,
        "financial": {
            "tickers": ["NVDA", "AMD"],
            "fiscal_year": 2025,
            "as_of": CUTOFF,
            "metrics": ["revenue"],
        },
        "market": {
            "target": "NVDA",
            "peers": ["AMD"],
            "start_date": date(2025, 1, 1),
            "end_date": date(2025, 12, 31),
            "as_of": CUTOFF,
        },
    }

    arguments.update(overrides)

    return UnifiedCompetitorRequest(**arguments)


class FakeFinancialEngine:

    def analyze(self, request):

        return FinancialPeerResponse(
            request=request,
            status=CompetitorStatus.FAILED,
            coverage_ratio=0,
        )


class FakeMarketEngine:

    def analyze(self, request):

        return MarketPeerResponse(
            request=request,
            status=CompetitorStatus.UNAVAILABLE,
        )


class BrokenEngine:

    def analyze(self, request):

        raise RuntimeError("Synthetic failure")


class MissingDatasetEngine:

    def analyze(self, request):

        raise FileNotFoundError("Synthetic missing data")


class InvalidEngine:

    def analyze(self, request):

        return {
            "request": request.model_dump(mode="json"),
            "status": "success",
        }


def make_engine(**overrides):

    factories = {

        ResearchDomain.FINANCIAL: FakeFinancialEngine,

        ResearchDomain.MARKET: FakeMarketEngine,
    }

    factories.update({
        ResearchDomain(key): value
        for key, value in overrides.items()
    })

    return UnifiedCompetitorEngine(
        factories=factories
    )


def test_request_scope():

    request = make_request()

    assert request.tickers == ["NVDA", "AMD"]

    assert len(request.requested_domains) == 2


@pytest.mark.parametrize(
    "peers",
    [
        ["NVDA"],
        ["AMD", "AMD"],
        ["UNKNOWN"],
        [],
    ],
)
def test_invalid_peer_scope(peers):

    with pytest.raises(ValueError):

        make_request(peers=peers)


def test_missing_domains():

    with pytest.raises(ValueError):

        make_request(
            financial=None,
            market=None,
        )


def test_cutoff_mismatch():

    with pytest.raises(ValueError):

        make_request(
            as_of=date(2026, 11, 5)
        )


def test_financial_scope_mismatch():

    request = make_request()

    data = request.model_dump(mode="python")

    data["financial"]["tickers"] = ["NVDA", "MSFT"]

    with pytest.raises(ValueError):

        UnifiedCompetitorRequest.model_validate(data)


def test_market_scope_mismatch():

    request = make_request()

    data = request.model_dump(mode="python")

    data["market"]["peers"] = ["MSFT"]

    with pytest.raises(ValueError):

        UnifiedCompetitorRequest.model_validate(data)


def test_failed_and_unavailable():

    result = make_engine().analyze(make_request())

    assert result.status == CompetitorStatus.FAILED

    assert result.coverage.failed_domains == 1

    assert result.coverage.unavailable_domains == 1

    assert result.coverage.coverage_ratio == 0


def test_failure_isolation():

    result = make_engine(
        financial=BrokenEngine
    ).analyze(make_request())

    assert len(result.results) == 2

    assert result.coverage.failed_domains == 1

    assert result.coverage.unavailable_domains == 1


def test_missing_dataset():

    result = make_engine(
        financial=MissingDatasetEngine
    ).analyze(make_request())

    assert result.status == CompetitorStatus.UNAVAILABLE

    assert result.coverage.unavailable_domains == 2


def test_invalid_response_blocked():

    result = make_engine(
        financial=InvalidEngine
    ).analyze(make_request())

    assert result.status == CompetitorStatus.BLOCKED

    assert result.coverage.blocked_domains == 1


def test_no_rejected_data_publication():

    result = make_engine().analyze(make_request())

    assert all(
        item.data is None
        for item in result.results
    )


def test_lazy_initialization():

    engine = make_engine()

    assert engine.engines == {}

    engine.analyze(
        make_request(market=None)
    )

    assert set(engine.engines) == {
        ResearchDomain.FINANCIAL
    }


def test_engine_reuse():

    engine = make_engine()

    engine.analyze(make_request())

    first = engine.engines[ResearchDomain.FINANCIAL]

    engine.analyze(make_request())

    assert engine.engines[ResearchDomain.FINANCIAL] is first


def test_zero_orchestration_llm_calls():

    result = make_engine().analyze(make_request())

    assert result.orchestration_llm_calls == 0


def test_invalid_coverage():

    with pytest.raises(ValueError):

        UnifiedCoverage(
            requested_domains=2,
            successful_domains=1,
            partial_domains=0,
            unavailable_domains=1,
            blocked_domains=0,
            failed_domains=0,
            coverage_ratio=1,
        )


def test_rejected_domain_with_data():

    with pytest.raises(ValueError):

        DomainResult(
            domain=ResearchDomain.FINANCIAL,
            status=CompetitorStatus.BLOCKED,
            data={"revenue": 100},
        )


def test_accepted_domain_without_data():

    with pytest.raises(ValueError):

        DomainResult(
            domain=ResearchDomain.FINANCIAL,
            status=CompetitorStatus.SUCCESS,
        )


def test_json_roundtrip():

    result = make_engine().analyze(make_request())

    restored = type(result).model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_tampered_overall_status():

    result = make_engine().analyze(make_request())

    payload = result.model_dump(mode="python")

    payload["status"] = "success"

    with pytest.raises(ValueError):

        type(result).model_validate(payload)


def test_tampered_domain_coverage():

    result = make_engine().analyze(make_request())

    payload = result.model_dump(mode="python")

    payload["results"].pop()

    with pytest.raises(ValueError):

        type(result).model_validate(payload)
