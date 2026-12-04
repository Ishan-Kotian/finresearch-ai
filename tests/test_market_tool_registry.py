from datetime import date

from pydantic import BaseModel

from market.tools.registry import (
    MarketToolDefinition,
    MarketToolRegistry,
)


class ExampleRequest(BaseModel):

    ticker: str

    as_of: date


class ExampleResponse(BaseModel):

    status: str = "success"

    value: float = 100

    warnings: list[str] = []


def make_registry(handler=None):

    registry = MarketToolRegistry()

    registry.register(

        MarketToolDefinition(

            name="example",

            description="Example market tool",

            input_schema=ExampleRequest,

            handler=(
                handler
                or (lambda request: ExampleResponse())
            ),
        )
    )

    return registry


def arguments():

    return {

        "ticker": "NVDA",

        "as_of": "2026-11-04",
    }


def test_registered_tool():

    result = make_registry().execute(
        "example",
        arguments(),
    )

    assert result.status.value == "success"

    assert result.data["value"] == 100


def test_unknown_tool():

    result = make_registry().execute(
        "unknown",
        arguments(),
    )

    assert result.status.value == "blocked"


def test_invalid_arguments():

    result = make_registry().execute(
        "example",
        [],
    )

    assert result.status.value == "blocked"


def test_missing_argument():

    result = make_registry().execute(
        "example",
        {"ticker": "NVDA"},
    )

    assert result.status.value == "blocked"


def test_invalid_date():

    result = make_registry().execute(

        "example",

        {
            "ticker": "NVDA",
            "as_of": "invalid",
        },
    )

    assert result.status.value == "blocked"


def test_unexpected_argument():

    payload = arguments()

    payload["unknown"] = True

    result = make_registry().execute(
        "example",
        payload,
    )

    assert result.status.value == "blocked"


def test_nonfinite_result():

    registry = make_registry(

        lambda request: ExampleResponse(
            value=float("inf")
        )
    )

    result = registry.execute(
        "example",
        arguments(),
    )

    assert result.status.value == "error"

    assert not result.data


def test_blocked_payload_not_published():

    registry = make_registry(

        lambda request: ExampleResponse(
            status="blocked",
            value=999,
        )
    )

    result = registry.execute(
        "example",
        arguments(),
    )

    assert result.status.value == "blocked"

    assert not result.data


def test_partial_result():

    registry = make_registry(

        lambda request: ExampleResponse(
            status="partial"
        )
    )

    result = registry.execute(
        "example",
        arguments(),
    )

    assert result.status.value == "partial"


def test_handler_failure():

    def handler(request):

        raise RuntimeError("Internal error")

    result = make_registry(handler).execute(
        "example",
        arguments(),
    )

    assert result.status.value == "error"

    assert not result.data


def test_schema_discovery():

    tools = make_registry().list_tools()

    assert len(tools) == 1

    assert tools[0]["name"] == "example"

    assert "ticker" in (
        tools[0]["parameters"]["properties"]
    )
