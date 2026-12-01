import time
import json
import hashlib

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from llm.ollama_client import OllamaClient

from llm.judge_v3_schemas import (
    RelevanceJudgmentV3,
)

from prompts.relevance_judge_v3 import (
    PROMPT_VERSION,
    build_judge_v3_messages,
)

from evaluation.evidence_spans import (
    EvidenceSpan,
    SPAN_VERSION,
    build_evidence_spans,
    resolve_evidence_ids,
)


JUDGE_VERSION = "3.0.0"


def hash_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def hash_messages(messages):

    return hash_text(
        json.dumps(
            messages,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


class FinancialJudgmentV3(BaseModel):

    query_id: str
    chunk_id: str
    ticker: str
    split: str

    relevance: int = Field(
        ge=0,
        le=3,
    )

    explanation: str

    evidence_ids: list[str]

    evidence: list[EvidenceSpan]

    total_available_spans: int

    source_url: str

    model: str
    model_digest: str

    judge_version: str
    prompt_version: str
    span_version: str

    prompt_sha256: str
    input_sha256: str
    passage_sha256: str
    registry_sha256: str

    latency_ms: float
    segmentation_latency_ms: float
    inference_latency_ms: float
    resolution_latency_ms: float

    prompt_tokens: int
    completion_tokens: int
    tokens_per_second: float
    retry_count: int

    judged_at: str


class FinancialLLMJudgeV3:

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

            self.close()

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

    def verify_model(self):

        current = (
            self.client.get_model_info()
        )

        if current.get("digest") != self.model_digest:

            raise RuntimeError(
                "Model digest changed during run"
            )

    def judge(self, record):

        start = time.perf_counter()

        required = [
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

        for field in required:

            if (
                field not in record
                or record[field] is None
            ):

                raise ValueError(
                    f"Missing required field: {field}"
                )

        passage = record["text"]

        segmentation_start = (
            time.perf_counter()
        )

        spans = build_evidence_spans(
            passage
        )

        segmentation_ms = (
            time.perf_counter()
            - segmentation_start
        ) * 1000

        messages = build_judge_v3_messages(
            record,
            spans,
        )

        registry_hash = hash_text(
            json.dumps(
                [
                    span.model_dump()
                    for span in spans
                ],
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

        self.verify_model()

        judgment, telemetry = (
            self.client.structured_chat(
                messages=messages,
                schema=RelevanceJudgmentV3,
                temperature=0.0,
                max_tokens=512,
            )
        )

        self.verify_model()

        resolution_start = (
            time.perf_counter()
        )

        selected = resolve_evidence_ids(
            passage=passage,
            spans=spans,
            evidence_ids=judgment.evidence_ids,
        )

        for span in selected:

            source = passage[
                span.start_offset:
                span.end_offset
            ]

            if source != span.text:

                raise ValueError(
                    "Resolved evidence mismatch"
                )

        resolution_ms = (
            time.perf_counter()
            - resolution_start
        ) * 1000

        return FinancialJudgmentV3(

            query_id=record["query_id"],

            chunk_id=record["chunk_id"],

            ticker=record["ticker"],

            split=record["split"],

            relevance=judgment.relevance,

            explanation=judgment.explanation,

            evidence_ids=[
                span.span_id
                for span in selected
            ],

            evidence=selected,

            total_available_spans=len(spans),

            source_url=record["source_url"],

            model=telemetry.model,

            model_digest=self.model_digest,

            judge_version=JUDGE_VERSION,

            prompt_version=PROMPT_VERSION,

            span_version=SPAN_VERSION,

            prompt_sha256=hash_text(
                messages[0]["content"]
            ),

            input_sha256=hash_messages(
                messages
            ),

            passage_sha256=hash_text(
                passage
            ),

            registry_sha256=registry_hash,

            latency_ms=(
                time.perf_counter() - start
            ) * 1000,

            segmentation_latency_ms=(
                segmentation_ms
            ),

            inference_latency_ms=(
                telemetry.total_latency_ms
            ),

            resolution_latency_ms=(
                resolution_ms
            ),

            prompt_tokens=(
                telemetry.prompt_tokens
            ),

            completion_tokens=(
                telemetry.completion_tokens
            ),

            tokens_per_second=(
                telemetry.tokens_per_second
            ),

            retry_count=(
                telemetry.retry_count
            ),

            judged_at=datetime.now(
                timezone.utc
            ).isoformat(),
        )

    def close(self):

        if self.owns_client:

            self.client.close()
