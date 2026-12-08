from datetime import date

import pandas as pd
import pytest

from pydantic import ValidationError

from competitor.market_schemas import (
    MarketPeerRequest,
    MarketPeerResponse,
)

from competitor.market_engine import MarketPeerEngine

from competitor.taxonomy import CompetitorStatus

from market.history_store import HistoricalMarketStore


def make_request(**overrides):

    arguments = {
        "target": "NVDA",
        "peers": ["AMD", "MSFT"],
        "start_date": date(2024, 1, 1),
        "end_date": date(2024, 12, 31),
        "as_of": date(2026, 11, 4),
        "include_history": True,
    }

    arguments.update(overrides)

    return MarketPeerRequest(**arguments)


@pytest.fixture(scope="module")
def engine():

    return MarketPeerEngine()


@pytest.fixture(scope="module")
def result(engine):

    return engine.analyze(make_request())


def test_execution(result):

    assert result.status in {
        CompetitorStatus.SUCCESS,
        CompetitorStatus.PARTIAL,
    }


def test_target_excluded(result):

    assert "NVDA" not in result.peer_weights

    assert result.peer_weights == {
        "AMD": 0.5,
        "MSFT": 0.5,
    }


def test_company_count(result):

    assert len(result.companies) == 3


def test_common_observations(result):

    assert result.common_observations > 200


def test_history_count(result):

    assert len(result.history) == (
        result.common_observations
    )


def test_base_index(result):

    first = result.history[0]

    assert first.peer_index == pytest.approx(100)

    assert first.relative_index == pytest.approx(100)

    for value in first.normalized_prices.values():

        assert value == pytest.approx(100)


def test_relative_index_reconciliation(result):

    last = result.history[-1]

    assert (
        last.relative_index / 100 - 1
    ) == pytest.approx(
        result.relative.relative_return
    )


def test_benchmark_index_reconciliation(result):

    assert (
        result.history[-1].peer_index / 100 - 1
    ) == pytest.approx(
        result.benchmark.cumulative_return
    )


def test_no_future_observations(result):

    for item in result.history:

        assert item.date <= result.request.as_of

        assert item.date <= result.request.end_date


def test_evidence_scope(result):

    assert {
        item.ticker
        for item in result.evidence
    } == {
        "NVDA",
        "AMD",
        "MSFT",
    }


def test_evidence_fingerprints(result):

    for item in result.evidence:

        assert len(item.series_sha256) == 64


def test_reproducibility(engine, result):

    repeated = engine.analyze(make_request())

    assert repeated.evidence == result.evidence

    assert repeated.relative == result.relative

    assert repeated.rankings == result.rankings


def test_json_roundtrip(result):

    restored = MarketPeerResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_no_history(engine):

    result = engine.analyze(
        make_request(include_history=False)
    )

    assert result.relative is not None

    assert result.history == []


def test_self_benchmark_blocked():

    with pytest.raises(ValidationError):

        make_request(peers=["NVDA"])


def test_duplicate_peers_blocked():

    with pytest.raises(ValidationError):

        make_request(peers=["AMD", "amd"])


def test_unknown_peer_blocked():

    with pytest.raises(ValidationError):

        make_request(peers=["UNKNOWN"])


def test_future_period_blocked():

    with pytest.raises(ValidationError):

        make_request(
            end_date=date(2027, 1, 1)
        )


def test_missing_market_period(engine):

    result = engine.analyze(
        make_request(
            start_date=date(2000, 1, 1),
            end_date=date(2000, 12, 31),
        )
    )

    assert result.status == (
        CompetitorStatus.UNAVAILABLE
    )

    assert result.companies == []

    assert result.evidence == []


def test_misaligned_market_dates():

    rows = []

    for ticker in ["NVDA", "AMD"]:

        for day in [2, 3, 4, 5]:

            if ticker == "AMD" and day == 3:

                continue

            price = 100 + day

            rows.append({
                "ticker": ticker,
                "date": date(2024, 1, day),
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price,
                "adj_close": price,
                "volume": 1000,
            })

    store = HistoricalMarketStore(
        pd.DataFrame(rows)
    )

    result = MarketPeerEngine(
        store=store
    ).analyze(
        make_request(
            peers=["AMD"],
            start_date=date(2024, 1, 2),
            end_date=date(2024, 1, 5),
        )
    )

    assert result.status == (
        CompetitorStatus.UNAVAILABLE
    )

    assert result.relative is None

    assert result.evidence == []


def test_single_peer_reconciliation(engine):

    result = engine.analyze(
        make_request(peers=["AMD"])
    )

    peer = next(
        item
        for item in result.companies
        if item.ticker == "AMD"
    )

    assert result.benchmark.cumulative_return == (
        pytest.approx(peer.cumulative_return)
    )


def test_tampered_peer_weights(result):

    payload = result.model_dump(mode="python")

    payload["peer_weights"] = {
        "AMD": 0.9,
        "MSFT": 0.1,
    }

    with pytest.raises(ValidationError):

        MarketPeerResponse.model_validate(
            payload
        )


def test_tampered_evidence_cutoff(result):

    payload = result.model_dump(mode="python")

    payload["evidence"][0]["last_observation"] = (
        date(2027, 1, 1)
    )

    with pytest.raises(ValidationError):

        MarketPeerResponse.model_validate(
            payload
        )
