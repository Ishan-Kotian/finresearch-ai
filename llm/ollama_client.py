
import time

import requests

from pydantic import BaseModel

from config.settings import (
    OLLAMA_BASE_URL,
    LLM_MODEL_NAME,
    LLM_CONTEXT_LENGTH,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_TEMPERATURE,
    LLM_SEED,
    LLM_THINK,
    LLM_TIMEOUT_SECONDS,
    LLM_MAX_RETRIES,
    LLM_KEEP_ALIVE,
)

from llm.schemas import (
    LLMMessage,
    LLMResponse,
)


class OllamaClient:

    RETRYABLE_STATUS_CODES = {
        429, 500, 502, 503, 504
    }

    def __init__(
        self,
        base_url=OLLAMA_BASE_URL,
        model=LLM_MODEL_NAME,
        timeout=LLM_TIMEOUT_SECONDS,
        max_retries=LLM_MAX_RETRIES,
        context_length=LLM_CONTEXT_LENGTH,
        session=None,
    ):

        if timeout <= 0:
            raise ValueError(
                "Timeout must be positive"
            )

        if max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative"
            )

        if context_length <= 0:
            raise ValueError(
                "Context length must be positive"
            )

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.context_length = context_length

        self.session = (
            session
            if session is not None
            else requests.Session()
        )

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

    def health_check(self):

        response = self.session.get(
            f"{self.base_url}/api/version",
            timeout=10,
        )

        response.raise_for_status()

        return response.json()

    def list_models(self):

        response = self.session.get(
            f"{self.base_url}/api/tags",
            timeout=10,
        )

        response.raise_for_status()

        return response.json().get(
            "models", []
        )

    def get_model_info(self):

        for model in self.list_models():

            if (
                model.get("name") == self.model
                or model.get("model") == self.model
            ):

                return model

        raise RuntimeError(
            f"Model not installed: {self.model}"
        )

    def get_running_models(self):

        response = self.session.get(
            f"{self.base_url}/api/ps",
            timeout=10,
        )

        response.raise_for_status()

        return response.json().get(
            "models", []
        )

    def _request_with_retry(self, payload):

        for attempt in range(
            self.max_retries + 1
        ):

            try:

                response = self.session.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )

                response.raise_for_status()

                return response.json(), attempt

            except requests.HTTPError as error:

                status = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                if (
                    status not in
                    self.RETRYABLE_STATUS_CODES
                    or attempt == self.max_retries
                ):

                    raise

            except (
                requests.ConnectionError,
                requests.Timeout,
            ):

                if attempt == self.max_retries:

                    raise

            time.sleep(2 ** attempt)

        raise RuntimeError(
            "Request retry loop exhausted"
        )

    def chat(
        self,
        messages,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
        think=LLM_THINK,
        response_schema=None,
    ):

        if not messages:

            raise ValueError(
                "Messages cannot be empty"
            )

        if not 0 <= temperature <= 2:

            raise ValueError(
                "Temperature must be between 0 and 2"
            )

        if not 1 <= max_tokens < self.context_length:

            raise ValueError(
                "Invalid output token budget"
            )

        validated_messages = [

            LLMMessage.model_validate(
                message
            ).model_dump()

            for message in messages
        ]

        payload = {

            "model": self.model,

            "messages": validated_messages,

            "stream": False,

            "think": think,

            "keep_alive": LLM_KEEP_ALIVE,

            "options": {

                "temperature": temperature,

                "seed": LLM_SEED,

                "num_ctx": self.context_length,

                "num_predict": max_tokens,
            },
        }

        if response_schema is not None:

            payload["format"] = (
                response_schema.model_json_schema()
            )

        start = time.perf_counter()

        data, retry_count = (
            self._request_with_retry(payload)
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        if not data.get("done"):

            raise RuntimeError(
                "Incomplete Ollama response"
            )

        if data.get("done_reason") == "length":

            raise RuntimeError(
                "Model reached output token limit"
            )

        message = data.get("message", {})

        content = message.get("content", "")

        if not isinstance(content, str):
            raise RuntimeError(
                "Invalid model response content"
            )

        if not content.strip():

            raise RuntimeError(
                "Empty model response"
            )

        thinking_present = bool(
            message.get("thinking", "")
        )

        if not think and thinking_present:

            raise RuntimeError(
                "Unexpected thinking response"
            )

        prompt_tokens = int(
            data.get("prompt_eval_count", 0)
        )

        completion_tokens = int(
            data.get("eval_count", 0)
        )

        prompt_seconds = (
            data.get("prompt_eval_duration", 0)
            / 1e9
        )

        generation_seconds = (
            data.get("eval_duration", 0)
            / 1e9
        )

        return LLMResponse(

            model=data.get(
                "model", self.model
            ),

            content=content,

            prompt_tokens=prompt_tokens,

            completion_tokens=completion_tokens,

            total_latency_ms=round(
                elapsed_ms, 3
            ),

            load_latency_ms=round(
                data.get("load_duration", 0)
                / 1e6, 3
            ),

            prompt_latency_ms=round(
                prompt_seconds * 1000, 3
            ),

            generation_latency_ms=round(
                generation_seconds * 1000, 3
            ),

            tokens_per_second=round(
                completion_tokens / generation_seconds
                if generation_seconds else 0.0,
                3,
            ),

            prompt_tokens_per_second=round(
                prompt_tokens / prompt_seconds
                if prompt_seconds else 0.0,
                3,
            ),

            thinking_present=thinking_present,

            done=data["done"],

            done_reason=data.get("done_reason"),

            retry_count=retry_count,
        )

    def structured_chat(
        self,
        messages,
        schema: type[BaseModel],
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
    ):

        response = self.chat(

            messages=messages,

            temperature=temperature,

            max_tokens=max_tokens,

            think=False,

            response_schema=schema,
        )

        parsed = schema.model_validate_json(
            response.content
        )

        return parsed, response

    def unload_model(self):

        response = self.session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "keep_alive": 0,
            },
            timeout=60,
        )

        response.raise_for_status()

        return response.json()

    def close(self):

        self.session.close()
