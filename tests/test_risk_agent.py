from datetime import date
from decimal import Decimal

import pytest

from pydantic import ValidationError

from agents.risk_schemas import (
    RiskIntent,
    RiskAgentRequest,
    RiskAgentResponse,
)

from agents.nodes.risk_analyst import (
    RiskIntelligenceAgent,
)

from agents.tools.risk_router import (
    select_engine,
    build_assessment_request,
)

from agents.tools.risk_executor import (
    RiskExecutor,
)

from agents.tools.risk_output_guard import (
    validate_risk_output,
    RiskIntegrityError,
)


@pytest.fixture
def portfolio_request():

    return RiskAgentRequest(
        question="Stress test NVIDIA and AMD.",
        intent="portfolio_stress",
        tickers=["NVDA", "AMD"],
        as_of=date(2026, 11, 4),
        portfolio_value="100000",
        weights={
            "NVDA": "0.60",
            "AMD": "0.40",
        },
        shocks={
            "NVDA": "-0.30",
            "AMD": "-0.20",
        },
    )


@pytest.mark.parametrize(
    "intent,expected",
    [
        ("comprehensive", "unified_risk"),
        ("financial", "unified_risk"),
        ("market", "unified_risk"),
        ("qualitative", "unified_risk"),
        ("financial_stress", "financial_stress"),
        ("portfolio_stress", "portfolio_stress"),
        ("historical_replay", "historical_replay"),
    ],
)
def test_engine_routing(intent, expected):

    assert select_engine(
        RiskIntent(intent)
    ) == expected


def test_portfolio_agent(portfolio_request):

    result = RiskIntelligenceAgent().research(
        portfolio_request
    )

    assert result.status.value == "success"

    assert result.selected_engine == "portfolio_stress"

    assert Decimal(
        result.data["stressed_value"]
    ) == Decimal("74000")

    assert result.telemetry.engine_calls == 1

    assert result.telemetry.routing_model_calls == 0

    assert result.telemetry.validation_performed


def test_lazy_initialization(portfolio_request):

    executor = RiskExecutor()

    result = RiskIntelligenceAgent(
        executor=executor
    ).research(portfolio_request)

    assert result.status.value == "success"

    assert executor.unified_engine is None

    assert executor.scenario_engine is None

    assert executor.historical_engine is None


def test_company_scope_violation(portfolio_request):

    payload = portfolio_request.model_dump()

    payload["question"] = (
        "Stress test NVIDIA, AMD and MSFT."
    )

    request = RiskAgentRequest.model_validate(
        payload
    )

    result = RiskIntelligenceAgent().research(
        request
    )

    assert result.status.value == "blocked"

    assert result.telemetry.engine_calls == 0

    assert result.data == {}


@pytest.mark.parametrize(
    "updates",
    [
        {"tickers": ["UNKNOWN"]},
        {"tickers": ["NVDA", "NVDA"]},
        {"tickers": ["NVDA"]},
        {"weights": {"NVDA": "0.8", "AMD": "0.8"}},
        {"shocks": {"NVDA": "-1.5", "AMD": "-0.2"}},
        {"portfolio_value": "-100"},
        {"portfolio_value": None},
        {"shocks": None},
        {"weights": None},
        {"fiscal_year": 2027},
    ],
)
def test_invalid_portfolio_requests(
    portfolio_request,
    updates,
):

    payload = portfolio_request.model_dump()

    payload.update(updates)

    with pytest.raises(ValidationError):

        RiskAgentRequest.model_validate(
            payload
        )


def test_future_market_window():

    with pytest.raises(ValidationError):

        RiskAgentRequest(
            question="Assess NVIDIA market risk.",
            intent="market",
            tickers=["NVDA"],
            as_of=date(2024, 12, 31),
            start_date=date(2024, 1, 1),
            end_date=date(2025, 12, 31),
        )


def test_missing_fiscal_year():

    with pytest.raises(ValidationError):

        RiskAgentRequest(
            question="Assess NVIDIA financial risk.",
            intent="financial",
            tickers=["NVDA"],
            as_of=date(2026, 11, 4),
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31),
        )


def test_market_category_selection():

    request = RiskAgentRequest(
        question="Assess NVIDIA market risk.",
        intent="market",
        tickers=["NVDA"],
        as_of=date(2026, 11, 4),
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
    )

    routed = build_assessment_request(request)

    assert {
        item.value
        for item in routed.categories
    } == {
        "market",
        "tail_risk",
    }

    assert routed.include_qualitative is False


def test_historical_custom_shocks_rejected(
    portfolio_request,
):

    payload = portfolio_request.model_dump()

    payload.update({
        "intent": "historical_replay",
        "start_date": date(2022, 1, 1),
        "end_date": date(2022, 12, 31),
    })

    with pytest.raises(ValidationError):

        RiskAgentRequest.model_validate(
            payload
        )


def test_wrong_engine_rejected(portfolio_request):

    with pytest.raises(RiskIntegrityError):

        validate_risk_output(
            "financial_stress",
            {},
            portfolio_request,
        )


class BrokenExecutor:

    def execute(self, engine, request):

        raise RuntimeError(
            "Simulated execution failure"
        )


def test_engine_failure(portfolio_request):

    result = RiskIntelligenceAgent(
        executor=BrokenExecutor()
    ).research(portfolio_request)

    assert result.status.value == "failed"

    assert result.data == {}

    assert result.telemetry.engine_calls == 1


class TamperedExecutor:

    def execute(self, engine, request):

        result = RiskExecutor().execute(
            engine,
            request,
        )

        return result.model_copy(
            update={
                "stressed_value": Decimal("999999")
            }
        )


def test_tampered_result_blocked(
    portfolio_request,
):

    result = RiskIntelligenceAgent(
        executor=TamperedExecutor()
    ).research(portfolio_request)

    assert result.status.value == "blocked"

    assert result.data == {}


class WrongPortfolioExecutor:

    def execute(self, engine, request):

        payload = request.model_dump()

        payload["portfolio_value"] = "200000"

        changed = RiskAgentRequest.model_validate(
            payload
        )

        return RiskExecutor().execute(
            engine,
            changed,
        )


def test_wrong_capital_blocked(
    portfolio_request,
):

    result = RiskIntelligenceAgent(
        executor=WrongPortfolioExecutor()
    ).research(portfolio_request)

    assert result.status.value == "blocked"

    assert result.data == {}


def test_payload_budget(
    portfolio_request,
    monkeypatch,
):

    monkeypatch.setattr(
        "agents.tools.risk_output_guard."
        "MAX_RISK_PAYLOAD_BYTES",
        10,
    )

    result = RiskIntelligenceAgent().research(
        portfolio_request
    )

    assert result.status.value == "blocked"

    assert result.data == {}


def test_response_roundtrip(portfolio_request):

    result = RiskIntelligenceAgent().research(
        portfolio_request
    )

    restored = RiskAgentResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_repeated_requests(portfolio_request):

    agent = RiskIntelligenceAgent()

    first = agent.research(portfolio_request)

    second = agent.research(portfolio_request)

    assert first.request_id != second.request_id

    assert first.data == second.data

    assert first.telemetry.engine_calls == 1

    assert second.telemetry.engine_calls == 1


def test_rejected_response_cannot_publish(
    portfolio_request,
):

    with pytest.raises(ValidationError):

        RiskAgentResponse(
            request=portfolio_request,
            status="blocked",
            data={"profit_loss": 100},
        )
