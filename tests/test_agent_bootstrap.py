import pytest

from pydantic import ValidationError

from agents.schemas import (
    AgentResearchRequest,
    AgentName,
    AgentStatus,
)

from agents.state import (
    create_initial_state,
)

from agents.graphs.bootstrap import (
    build_bootstrap_graph,
)


def make_request(**updates):

    payload = {

        "question": "Compare NVIDIA and Microsoft revenue",

        "tickers": ["NVDA", "MSFT"],

        "as_of": "2026-11-04",
    }

    payload.update(updates)

    return AgentResearchRequest(**payload)


def test_request_creation():

    request = make_request()

    assert request.tickers == ["NVDA", "MSFT"]


def test_ticker_normalization():

    request = make_request(
        tickers=[" nvda ", "msft"]
    )

    assert request.tickers == ["NVDA", "MSFT"]


def test_duplicate_tickers_removed():

    request = make_request(
        tickers=["NVDA", "NVDA"]
    )

    assert request.tickers == ["NVDA"]


def test_invalid_ticker():

    with pytest.raises(ValidationError):

        make_request(tickers=["TSLA"])


def test_invalid_mode():

    with pytest.raises(ValidationError):

        make_request(mode="unknown")


def test_blank_question():

    with pytest.raises(ValidationError):

        make_request(question="   ")


def test_extra_arguments():

    with pytest.raises(ValidationError):

        make_request(sql="SELECT 1")


def test_missing_cutoff():

    with pytest.raises(ValidationError):

        AgentResearchRequest(
            question="NVIDIA revenue"
        )


def test_initial_state():

    state = create_initial_state(
        make_request()
    )

    assert state["status"] == "pending"

    assert state["iterations"] == 0

    assert state["results"] == []


def test_unique_request_ids():

    first = create_initial_state(make_request())

    second = create_initial_state(make_request())

    assert first["request_id"] != second["request_id"]


def test_graph_compiles():

    assert build_bootstrap_graph() is not None


def test_graph_task_creation():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    assert result["status"] == "planned"

    assert len(result["tasks"]) == 1


def test_financial_agent_assignment():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    task = result["tasks"][0]

    assert task.agent == AgentName.FINANCIAL

    assert task.status == AgentStatus.PENDING


def test_graph_preserves_cutoff():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    assert (
        result["tasks"][0].parameters["as_of"]
        == "2026-11-04"
    )


def test_graph_event_accumulation():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    assert len(result["events"]) == 2

    assert result["events"][0].node == "validate_request"

    assert result["events"][1].node == "prepare_task"


def test_graph_iteration_count():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    assert result["iterations"] == 1


def test_company_inference():

    graph = build_bootstrap_graph()

    request = make_request(

        question="Analyze NVIDIA revenue",

        tickers=[],
    )

    result = graph.invoke(
        create_initial_state(request)
    )

    assert result["request"].tickers == ["NVDA"]


def test_clarification_route():

    graph = build_bootstrap_graph()

    request = make_request(

        question="Analyze financial performance",

        tickers=[],
    )

    result = graph.invoke(
        create_initial_state(request)
    )

    assert result["status"] == "clarification_required"

    assert result["tasks"] == []

    assert result["answer"]


def test_no_fabricated_results():

    graph = build_bootstrap_graph()

    result = graph.invoke(
        create_initial_state(make_request())
    )

    assert result["results"] == []

    assert result["tool_calls"] == []
