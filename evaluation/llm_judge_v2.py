import hashlib
import json
import time

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from llm.ollama_client import OllamaClient
from llm.schemas import RelevanceJudgment

from prompts.relevance_judge import (
    PROMPT_VERSION,
    build_judge_messages,
)

from evaluation.llm_judge import (
    validate_judgment,
)

from evaluation.safe_grounding import (
    safe_ground_evidence_quote,
    SAFE_GROUNDING_VERSION,
)


JUDGE_VERSION = "2.0.0"


class FinancialJudgmentV2(BaseModel):

    query_id: str

    chunk_id: str

    ticker: str

    split: str

    relevance: int = Field(ge=0, le=3)

    explanation: str

    evidence_quote: str

    original_evidence_quote: str

    grounding_method: str

    grounding_corrected: bool

    source_start_offset: int = Field(ge=0)

    source_end_offset: int = Field(ge=0)

    source_url: str

    model: str

    model_digest: str

    judge_version: str

    prompt_version: str

    grounding_version: str

    prompt_sha256: str

    input_sha256: str

    passage_sha256: str

    latency_ms: float = Field(ge=0)

    inference_latency_ms: float = Field(ge=0)

    grounding_latency_ms: float = Field(ge=0)

    prompt_tokens: int = Field(ge=0)

    completion_tokens: int = Field(ge=0)

    tokens_per_second: float = Field(ge=0)

    retry_count: int = Field(ge=0)

    judged_at: str


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def hash_messages(messages):

    serialized = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hash_text(serialized)


class FinancialLLMJudgeV2:

    def __init__(self, client=None):

        self.owns_client = client is None

        self.client = (
            client
            if client is not None
            else OllamaClient()
        )

        try:

            self.model_info = (
                self.client.get_model_info()
            )

            self.model_digest = (
                self.model_info.get("digest")
            )

            if not self.model_digest:

                raise ValueError(
                    "Model digest is required"
                )

        except Exception:

            if self.owns_client:
                self.client.close()

            raise

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close()

    def judge(self, record):

        start = time.perf_counter()

        required_fields = [
            "query_id",
            "chunk_id",
            "ticker",
            "split",
            "query",
            "text",
            "form",
            "filing_date",
            "section_name",
            "source_url",
        ]

        for field in required_fields:

            if field not in record:

                raise ValueError(
                    f"Missing field: {field}"
                )

            if record[field] is None:

                raise ValueError(
                    f"Null field: {field}"
                )

        passage = record["text"]

        messages = build_judge_messages(
            question=record["query"],
            passage=passage,
            ticker=record["ticker"],
            form=record["form"],
            filing_date=str(
                record["filing_date"]
            ),
            section_name=record["section_name"],
            expected_evidence=record.get(
                "expected_evidence"
            ),
        )

        raw_judgment, telemetry = (
            self.client.structured_chat(
                messages=messages,
                schema=RelevanceJudgment,
                temperature=0.0,
                max_tokens=512,
            )
        )

        grounding_start = time.perf_counter()

        grounded = safe_ground_evidence_quote(
            quote=raw_judgment.evidence_quote,
            passage=passage,
        )

        corrected = (
            RelevanceJudgment.model_validate({
                **raw_judgment.model_dump(),
                "evidence_quote": (
                    grounded.grounded_quote
                ),
            })
        )

        validate_judgment(
            corrected,
            passage,
        )

        extracted = passage[
            grounded.start_offset:
            grounded.end_offset
        ]

        if extracted != corrected.evidence_quote:

            raise ValueError(
                "Evidence offset validation failed"
            )

        grounding_latency = (
            time.perf_counter()
            - grounding_start
        ) * 1000

        total_latency = (
            time.perf_counter() - start
        ) * 1000

        return FinancialJudgmentV2(
            query_id=record["query_id"],
            chunk_id=record["chunk_id"],
            ticker=record["ticker"],
            split=record["split"],
            relevance=corrected.relevance,
            explanation=corrected.explanation,
            evidence_quote=corrected.evidence_quote,
            original_evidence_quote=(
                raw_judgment.evidence_quote
            ),
            grounding_method=grounded.method,
            grounding_corrected=grounded.corrected,
            source_start_offset=grounded.start_offset,
            source_end_offset=grounded.end_offset,
            source_url=record["source_url"],
            model=telemetry.model,
            model_digest=self.model_digest,
            judge_version=JUDGE_VERSION,
            prompt_version=PROMPT_VERSION,
            grounding_version=SAFE_GROUNDING_VERSION,
            prompt_sha256=hash_text(
                messages[0]["content"]
            ),
            input_sha256=hash_messages(messages),
            passage_sha256=hash_text(passage),
            latency_ms=total_latency,
            inference_latency_ms=(
                telemetry.total_latency_ms
            ),
            grounding_latency_ms=grounding_latency,
            prompt_tokens=telemetry.prompt_tokens,
            completion_tokens=telemetry.completion_tokens,
            tokens_per_second=telemetry.tokens_per_second,
            retry_count=telemetry.retry_count,
            judged_at=datetime.now(
                timezone.utc
            ).isoformat(),
        )

    def close(self):

        if self.owns_client:

            self.client.close()
