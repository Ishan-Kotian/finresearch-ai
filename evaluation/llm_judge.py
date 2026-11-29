import hashlib
from datetime import datetime, timezone

from pydantic import BaseModel

from llm.ollama_client import OllamaClient
from llm.schemas import RelevanceJudgment

from prompts.relevance_judge import (
    PROMPT_VERSION,
    build_judge_messages,
)


class FinancialJudgmentResult(BaseModel):

    query_id: str
    chunk_id: str
    ticker: str
    split: str

    relevance: int
    explanation: str
    evidence_quote: str

    model: str
    prompt_version: str
    prompt_sha256: str

    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    tokens_per_second: float

    judged_at: str


def validate_judgment(
    judgment: RelevanceJudgment,
    passage: str,
):

    quote = judgment.evidence_quote

    if quote and quote not in passage:
        raise ValueError(
            "Evidence quote is not verbatim"
        )

    if judgment.relevance >= 2 and not quote.strip():
        raise ValueError(
            "Relevant judgment lacks evidence"
        )

    if judgment.relevance == 0 and quote:
        raise ValueError(
            "Irrelevant judgment must have an empty quote"
        )

    return True


class FinancialLLMJudge:

    def __init__(self, client=None):

        self.client = (
            client
            if client is not None
            else OllamaClient()
        )

    def judge(self, record: dict):

        messages = build_judge_messages(
            question=record["query"],
            passage=record["text"],
            ticker=record["ticker"],
            form=record["form"],
            filing_date=str(record["filing_date"]),
            section_name=record["section_name"],
            expected_evidence=record.get(
                "expected_evidence"
            ),
        )

        prompt_hash = hashlib.sha256(
            messages[0]["content"].encode("utf-8")
        ).hexdigest()

        judgment, telemetry = (
            self.client.structured_chat(
                messages=messages,
                schema=RelevanceJudgment,
                temperature=0.0,
                max_tokens=512,
            )
        )

        validate_judgment(
            judgment,
            record["text"],
        )

        return FinancialJudgmentResult(
            query_id=record["query_id"],
            chunk_id=record["chunk_id"],
            ticker=record["ticker"],
            split=record["split"],

            relevance=judgment.relevance,
            explanation=judgment.explanation,
            evidence_quote=judgment.evidence_quote,

            model=telemetry.model,
            prompt_version=PROMPT_VERSION,
            prompt_sha256=prompt_hash,

            latency_ms=telemetry.total_latency_ms,
            prompt_tokens=telemetry.prompt_tokens,
            completion_tokens=telemetry.completion_tokens,
            tokens_per_second=telemetry.tokens_per_second,

            judged_at=datetime.now(
                timezone.utc
            ).isoformat(),
        )

    def close(self):

        self.client.close()
