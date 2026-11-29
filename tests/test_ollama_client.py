
import json

from unittest.mock import Mock, patch

import pytest
import requests

from pydantic import ValidationError

from llm.ollama_client import OllamaClient
from llm.schemas import (
    LLMMessage,
    RelevanceJudgment,
)


MESSAGES = [
    {
        "role": "user",
        "content": "Explain gross profit.",
    }
]


@pytest.fixture
def mock_session():

    return Mock(spec=requests.Session)


@pytest.fixture
def client(mock_session):

    return OllamaClient(
        session=mock_session,
        max_retries=2,
    )


@pytest.fixture
def valid_response():

    return {
        "model": "qwen3:8b",
        "message": {
            "content": "Revenue minus COGS."
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 100,
        "eval_count": 50,
        "load_duration": 1_000_000,
        "prompt_eval_duration": 100_000_000,
        "eval_duration": 2_000_000_000,
    }


def make_response(data):

    response = Mock()

    response.json.return_value = data

    response.raise_for_status.return_value = None

    return response


def test_health_check(
    client,
    mock_session,
):

    mock_session.get.return_value = (
        make_response({"version": "test"})
    )

    assert client.health_check() == {
        "version": "test"
    }


def test_list_models(
    client,
    mock_session,
):

    mock_session.get.return_value = (
        make_response({
            "models": [
                {"name": "qwen3:8b"}
            ]
        })
    )

    assert len(client.list_models()) == 1


def test_get_model_info(
    client,
    mock_session,
):

    mock_session.get.return_value = (
        make_response({
            "models": [
                {
                    "name": "qwen3:8b",
                    "digest": "test-digest",
                }
            ]
        })
    )

    assert (
        client.get_model_info()["digest"]
        == "test-digest"
    )


def test_missing_model(
    client,
    mock_session,
):

    mock_session.get.return_value = (
        make_response({"models": []})
    )

    with pytest.raises(RuntimeError):

        client.get_model_info()


def test_valid_chat(
    client,
    mock_session,
    valid_response,
):

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    result = client.chat(MESSAGES)

    assert result.content == (
        "Revenue minus COGS."
    )

    assert result.done is True


def test_generation_telemetry(
    client,
    mock_session,
    valid_response,
):

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    result = client.chat(MESSAGES)

    assert result.tokens_per_second == 25.0

    assert result.prompt_tokens_per_second == 1000.0

    assert result.completion_tokens == 50

    assert result.load_latency_ms == 1.0


def test_thinking_disabled(
    client,
    mock_session,
    valid_response,
):

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    client.chat(MESSAGES)

    payload = (
        mock_session.post.call_args.kwargs["json"]
    )

    assert payload["think"] is False

    assert payload["stream"] is False


def test_empty_messages(client):

    with pytest.raises(ValueError):

        client.chat([])


def test_invalid_message_role():

    with pytest.raises(ValidationError):

        LLMMessage(
            role="invalid",
            content="Hello",
        )


def test_blank_message():

    with pytest.raises(ValidationError):

        LLMMessage(
            role="user",
            content="   ",
        )


def test_invalid_temperature(client):

    with pytest.raises(ValueError):

        client.chat(
            MESSAGES,
            temperature=-1,
        )


def test_invalid_token_budget(client):

    with pytest.raises(ValueError):

        client.chat(
            MESSAGES,
            max_tokens=0,
        )


def test_empty_response(
    client,
    mock_session,
    valid_response,
):

    valid_response["message"]["content"] = ""

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    with pytest.raises(
        RuntimeError,
        match="Empty model response",
    ):

        client.chat(MESSAGES)


def test_incomplete_response(
    client,
    mock_session,
    valid_response,
):

    valid_response["done"] = False

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    with pytest.raises(
        RuntimeError,
        match="Incomplete",
    ):

        client.chat(MESSAGES)


def test_truncated_response(
    client,
    mock_session,
    valid_response,
):

    valid_response["done_reason"] = "length"

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    with pytest.raises(
        RuntimeError,
        match="output token limit",
    ):

        client.chat(MESSAGES)


def test_unexpected_thinking(
    client,
    mock_session,
    valid_response,
):

    valid_response["message"]["thinking"] = (
        "Unexpected reasoning"
    )

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected thinking",
    ):

        client.chat(MESSAGES)


@patch("llm.ollama_client.time.sleep")
def test_retry_connection_error(
    mock_sleep,
    client,
    mock_session,
    valid_response,
):

    mock_session.post.side_effect = [
        requests.ConnectionError(),
        make_response(valid_response),
    ]

    result = client.chat(MESSAGES)

    assert result.retry_count == 1

    assert mock_session.post.call_count == 2


@patch("llm.ollama_client.time.sleep")
def test_retry_exhaustion(
    mock_sleep,
    client,
    mock_session,
):

    mock_session.post.side_effect = (
        requests.Timeout()
    )

    with pytest.raises(requests.Timeout):

        client.chat(MESSAGES)

    assert mock_session.post.call_count == 3


@patch("llm.ollama_client.time.sleep")
def test_retry_http_503(
    mock_sleep,
    client,
    mock_session,
    valid_response,
):

    failed_response = Mock()

    failed_response.status_code = 503

    failed_response.raise_for_status.side_effect = (
        requests.HTTPError(
            response=failed_response
        )
    )

    mock_session.post.side_effect = [
        failed_response,
        make_response(valid_response),
    ]

    result = client.chat(MESSAGES)

    assert result.retry_count == 1


def test_no_retry_http_400(
    client,
    mock_session,
):

    failed_response = Mock()

    failed_response.status_code = 400

    failed_response.raise_for_status.side_effect = (
        requests.HTTPError(
            response=failed_response
        )
    )

    mock_session.post.return_value = (
        failed_response
    )

    with pytest.raises(requests.HTTPError):

        client.chat(MESSAGES)

    assert mock_session.post.call_count == 1


def test_structured_output(
    client,
    mock_session,
    valid_response,
):

    valid_response["message"]["content"] = (
        json.dumps({
            "relevance": 3,
            "explanation": "Directly answers the question.",
            "evidence_quote": "Revenue minus COGS.",
        })
    )

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    judgment, telemetry = (
        client.structured_chat(
            MESSAGES,
            RelevanceJudgment,
        )
    )

    assert judgment.relevance == 3

    assert telemetry.done is True

    payload = (
        mock_session.post.call_args.kwargs["json"]
    )

    assert "format" in payload


@pytest.mark.parametrize(
    "grade",
    [-1, 4, "3", 2.5, True],
)
def test_invalid_relevance_grade(grade):

    with pytest.raises(ValidationError):

        RelevanceJudgment(
            relevance=grade,
            explanation="Example explanation",
            evidence_quote="Example",
        )


def test_invalid_structured_json(
    client,
    mock_session,
    valid_response,
):

    valid_response["message"]["content"] = (
        "This is not JSON"
    )

    mock_session.post.return_value = (
        make_response(valid_response)
    )

    with pytest.raises(ValidationError):

        client.structured_chat(
            MESSAGES,
            RelevanceJudgment,
        )


def test_context_manager(
    mock_session,
):

    with OllamaClient(
        session=mock_session
    ) as client:

        assert client is not None

    mock_session.close.assert_called_once()


def test_unload_model(
    client,
    mock_session,
):

    mock_session.post.return_value = (
        make_response({
            "done": True,
            "done_reason": "unload",
        })
    )

    result = client.unload_model()

    assert result["done"] is True

    payload = (
        mock_session.post.call_args.kwargs["json"]
    )

    assert payload["keep_alive"] == 0
