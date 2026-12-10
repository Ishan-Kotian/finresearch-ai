import pytest

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorAgentStatus,
    CompetitorSecurityContext,
)

from agents.nodes.competitor_analyst import (
    CompetitorAnalystAgent,
)

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
    ResearchDomain,
)

from competitor.unified_engine import (
    UnifiedCompetitorEngine,
)

from competitor.financial_schemas import (
    FinancialPeerResponse,
)

from competitor.taxonomy import CompetitorStatus


CUTOFF = "2026-11-04"


def make_request(
    allowed_tickers=("NVDA", "AMD"),
    cutoff=CUTOFF,
):

    research = UnifiedCompetitorRequest(

        question="Compare NVIDIA and AMD revenue.",

        target="NVDA",

        peers=["AMD"],

        as_of=CUTOFF,

        financial={

            "tickers": ["NVDA", "AMD"],

            "fiscal_year": 2025,

            "as_of": CUTOFF,

            "metrics": ["revenue"],
        },
    )

    return CompetitorAgentRequest(

        research=research,

        context=CompetitorSecurityContext(

            allowed_tickers=allowed_tickers,

            as_of=cutoff,
        ),
    )


class FakeFailedFinancialEngine:

    def analyze(self, request):

        return FinancialPeerResponse(

            request=request,

            status=CompetitorStatus.FAILED,

            coverage_ratio=0,
        )


class FakeUnifiedEngine:

    def __init__(self):

        self.calls = 0

        self.engine = UnifiedCompetitorEngine(

            factories={

                ResearchDomain.FINANCIAL:
                    FakeFailedFinancialEngine,
            }
        )

    def analyze(self, request):

        self.calls += 1

        return self.engine.analyze(request)


class BrokenEngine:

    def analyze(self, request):

        raise RuntimeError("Synthetic engine failure")


class MissingEngine:

    def analyze(self, request):

        raise FileNotFoundError("Missing dataset")


class InvalidEngine:

    def analyze(self, request):

        return {
            "status": "success",
            "data": "Invalid response",
        }


class TamperedEngine:

    def analyze(self, request):

        response = FakeUnifiedEngine().analyze(
            request
        )

        payload = response.model_dump(mode="python")

        payload["status"] = "success"

        return payload


def test_context_normalization():

    context = CompetitorSecurityContext(

        allowed_tickers=("nvda", "amd"),

        as_of=CUTOFF,
    )

    assert context.allowed_tickers == (
        "NVDA",
        "AMD",
    )


@pytest.mark.parametrize(
    "tickers",
    [
        ("NVDA", "NVDA"),
        ("NVDA", "UNKNOWN"),
        ("NVDA",),
        (),
    ],
)
def test_invalid_context(tickers):

    with pytest.raises(ValueError):

        CompetitorSecurityContext(

            allowed_tickers=tickers,

            as_of=CUTOFF,
        )


def test_context_immutable():

    context = make_request().context

    with pytest.raises(ValueError):

        context.allowed_tickers = (
            "NVDA",
            "MSFT",
        )


def test_scope_violation():

    engine = FakeUnifiedEngine()

    agent = CompetitorAnalystAgent(engine=engine)

    response = agent.research(

        make_request(
            allowed_tickers=("NVDA", "MSFT")
        )
    )

    assert response.status == CompetitorAgentStatus.BLOCKED

    assert engine.calls == 0

    assert response.data is None


def test_cutoff_violation():

    engine = FakeUnifiedEngine()

    response = CompetitorAnalystAgent(
        engine=engine
    ).research(

        make_request(
            cutoff="2026-11-03"
        )
    )

    assert response.status == CompetitorAgentStatus.BLOCKED

    assert engine.calls == 0


def test_engine_call_count():

    engine = FakeUnifiedEngine()

    response = CompetitorAnalystAgent(
        engine=engine
    ).research(make_request())

    assert engine.calls == 1

    assert response.telemetry.engine_calls == 1


def test_engine_failure_status():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    assert response.status == CompetitorAgentStatus.FAILED

    assert response.data is None


def test_engine_exception():

    response = CompetitorAnalystAgent(
        engine=BrokenEngine()
    ).research(make_request())

    assert response.status == CompetitorAgentStatus.FAILED

    assert response.data is None


def test_missing_dataset():

    response = CompetitorAnalystAgent(
        engine=MissingEngine()
    ).research(make_request())

    assert response.status == CompetitorAgentStatus.UNAVAILABLE


def test_invalid_output():

    response = CompetitorAnalystAgent(
        engine=InvalidEngine()
    ).research(make_request())

    assert response.status == CompetitorAgentStatus.BLOCKED

    assert response.data is None


def test_tampered_output():

    response = CompetitorAnalystAgent(
        engine=TamperedEngine()
    ).research(make_request())

    assert response.status == CompetitorAgentStatus.BLOCKED


def test_zero_routing_llm_calls():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    assert response.telemetry.routing_llm_calls == 0


def test_execution_trace():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    assert response.telemetry.executed_nodes == [

        "validate_request",

        "build_plan",

        "execute_engine",

        "validate_output",

        "finalize",
    ]


def test_blocked_execution_trace():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(

        make_request(
            allowed_tickers=("NVDA", "MSFT")
        )
    )

    assert response.telemetry.executed_nodes == [

        "validate_request",

        "finalize",
    ]


def test_selected_domains():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    assert response.selected_domains == [
        "financial"
    ]


def test_json_roundtrip():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    restored = type(response).model_validate_json(
        response.model_dump_json()
    )

    assert restored == response


def test_invalid_accepted_response():

    response = CompetitorAnalystAgent(
        engine=FakeUnifiedEngine()
    ).research(make_request())

    payload = response.model_dump(mode="python")

    payload["status"] = "success"

    with pytest.raises(ValueError):

        type(response).model_validate(payload)


def test_real_financial_integration():

    agent = CompetitorAnalystAgent()

    response = agent.research(
        make_request()
    )

    assert response.status in {

        CompetitorAgentStatus.SUCCESS,

        CompetitorAgentStatus.PARTIAL,
    }, response.warnings

    assert response.data is not None

    assert response.telemetry.validation_performed

    assert response.telemetry.engine_calls == 1

    assert response.telemetry.payload_bytes > 0

    assert "FINANCIAL BENCHMARKING" in response.answer
