import time
from research.claim_deduplication import deduplicate_claims
import logging

from typing import Literal

from pydantic import BaseModel, Field

from config.settings import (
    RESEARCH_CONTEXT_WINDOW,
)

from llm.ollama_client import OllamaClient

from research.schemas import (
    ResearchRequest,
    ResearchEvidence,
    GeneratedResearchAnswer,
)

from research.query_understanding import (
    FinancialQueryUnderstanding,
)

from research.retrieval_router import (
    FinancialRetrievalRouter,
)

from research.adaptive_prompt import (
    AdaptiveFinancialPromptBuilder,
)


RAG_ENGINE_VERSION = "1.0.0"

logger = logging.getLogger(__name__)


class ValidatedClaim(BaseModel):

    claim: str

    evidence_ids: list[str]


class RAGTelemetry(BaseModel):

    query_understanding_ms: float = 0

    retrieval_ms: float = 0

    prompt_building_ms: float = 0

    inference_ms: float = 0

    validation_ms: float = 0

    total_latency_ms: float = 0

    estimated_input_tokens: int = 0

    actual_prompt_tokens: int = 0

    completion_tokens: int = 0

    tokens_per_second: float = 0

    prompt_attempts: int = 0

    llm_calls: int = 0


class FinancialRAGResponse(BaseModel):

    question: str

    status: Literal[
        "success",
        "partial",
        "insufficient_evidence",
        "clarification_required",
        "unsupported",
        "validation_failed",
        "generation_failed",
    ]

    answer: str

    tickers: list[str] = Field(
        default_factory=list
    )

    claims: list[ValidatedClaim] = Field(
        default_factory=list
    )

    sources: list[ResearchEvidence] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    insufficient_evidence: bool = False

    model: str | None = None

    prompt_sha256: str | None = None

    context_sha256: str | None = None

    telemetry: RAGTelemetry = Field(
        default_factory=RAGTelemetry
    )

    engine_version: str = RAG_ENGINE_VERSION


def validate_claim_references(
    generated,
    allowed_ids,
):

    allowed = set(allowed_ids)

    claims = []

    for item in generated.claims:

        text = item.claim.strip()

        ids = list(item.evidence_ids)

        if not text:
            raise ValueError("Empty claim")

        if not ids:
            raise ValueError(
                "Claim has no citations"
            )

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate citations in claim"
            )

        unknown = set(ids) - allowed

        if unknown:
            raise ValueError(
                f"Unknown evidence IDs: "
                f"{sorted(unknown)}"
            )

        claims.append(
            ValidatedClaim(
                claim=text,
                evidence_ids=ids,
            )
        )

    if not claims and not generated.insufficient_evidence:
        raise ValueError(
            "Empty claims require insufficient evidence"
        )

    return claims


def render_claims(claims):

    if not claims:
        return (
            "The available evidence is insufficient "
            "to answer this question."
        )

    return "\n\n".join(
        f"{item.claim} "
        + " ".join(
            f"[{evidence_id}]"
            for evidence_id in item.evidence_ids
        )
        for item in claims
    )


def resolve_sources(claims, context):

    cited_ids = {
        evidence_id
        for claim in claims
        for evidence_id in claim.evidence_ids
    }

    sources = [
        item.evidence
        for item in context.selected_evidence
        if item.evidence.evidence_id in cited_ids
    ]

    resolved_ids = {
        item.evidence_id
        for item in sources
    }

    if resolved_ids != cited_ids:
        raise ValueError(
            "Citation source resolution failed"
        )

    return sources


class FinancialRAGEngine:

    def __init__(
        self,
        understanding=None,
        router=None,
        adaptive_builder=None,
        client=None,
    ):

        self.understanding = (
            understanding
            if understanding is not None
            else FinancialQueryUnderstanding()
        )

        self.router = (
            router
            if router is not None
            else FinancialRetrievalRouter()
        )

        self.adaptive_builder = (
            adaptive_builder
            if adaptive_builder is not None
            else AdaptiveFinancialPromptBuilder()
        )

        self._owns_client = client is None

        self.client = (
            client
            if client is not None
            else OllamaClient(
                context_length=RESEARCH_CONTEXT_WINDOW
            )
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

    def close(self):

        if self._owns_client:
            self.client.close()

    def research(
        self,
        request: ResearchRequest,
    ) -> FinancialRAGResponse:

        start = time.perf_counter()

        telemetry = RAGTelemetry()

        tickers = []

        def finish(status, answer, **kwargs):

            telemetry.total_latency_ms = (
                time.perf_counter() - start
            ) * 1000

            return FinancialRAGResponse(
                question=request.question,
                status=status,
                answer=answer,
                tickers=tickers,
                telemetry=telemetry,
                **kwargs,
            )

        t0 = time.perf_counter()

        plan = self.understanding.understand(
            request
        )

        tickers = plan.tickers

        telemetry.query_understanding_ms = (
            time.perf_counter() - t0
        ) * 1000

        if plan.requires_clarification:

            return finish(
                "clarification_required",
                plan.clarification_reason
                or "Please clarify your research question.",
            )

        t0 = time.perf_counter()

        try:

            retrieval = self.router.retrieve(
                plan
            )

        except NotImplementedError as exc:

            return finish(
                "unsupported",
                str(exc),
            )

        telemetry.retrieval_ms = (
            time.perf_counter() - t0
        ) * 1000

        if not retrieval.results:

            return finish(
                "insufficient_evidence",
                "No relevant financial evidence was retrieved.",
                insufficient_evidence=True,
                limitations=retrieval.warnings,
            )

        t0 = time.perf_counter()

        fitted = self.adaptive_builder.build(
            plan,
            retrieval,
        )

        telemetry.prompt_building_ms = (
            time.perf_counter() - t0
        ) * 1000

        context = fitted.context

        prompt = fitted.prompt

        telemetry.prompt_attempts = fitted.attempts

        telemetry.estimated_input_tokens = (
            prompt.estimated_input_tokens
        )

        if not prompt.evidence_ids:

            return finish(
                "insufficient_evidence",
                "No evidence fits the model context window.",
                insufficient_evidence=True,
                limitations=context.warnings,
            )

        t0 = time.perf_counter()

        telemetry.llm_calls += 1

        try:

            generated, llm_response = (
                self.client.structured_chat(
                    messages=prompt.messages,
                    schema=GeneratedResearchAnswer,
                    temperature=0.0,
                    max_tokens=(
                        prompt.reserved_output_tokens
                    ),
                )
            )

        except Exception as exc:

            logger.exception("Structured generation failed")

            telemetry.inference_ms = (
                time.perf_counter() - t0
            ) * 1000

            return finish(
                "generation_failed",
                "The local model could not generate "
                "a valid structured response.",
                limitations=[
                    f"Generation error: "
                    f"{type(exc).__name__}"
                ],
                prompt_sha256=prompt.prompt_sha256,
                context_sha256=context.context_sha256,
            )

        telemetry.inference_ms = (
            time.perf_counter() - t0
        ) * 1000

        telemetry.actual_prompt_tokens = (
            llm_response.prompt_tokens
        )

        telemetry.completion_tokens = (
            llm_response.completion_tokens
        )

        telemetry.tokens_per_second = (
            llm_response.tokens_per_second
        )

        t0 = time.perf_counter()

        try:

            if (
                llm_response.prompt_tokens
                + llm_response.completion_tokens
                > RESEARCH_CONTEXT_WINDOW
            ):
                raise ValueError(
                    "Reported token usage exceeds context"
                )

            claims = validate_claim_references(
                generated,
                prompt.evidence_ids,
            )

            claims = deduplicate_claims(claims)

            sources = resolve_sources(
                claims,
                context,
            )

        except ValueError as exc:

            telemetry.validation_ms = (
                time.perf_counter() - t0
            ) * 1000

            return finish(
                "validation_failed",
                "The generated answer failed "
                "citation reference validation.",
                limitations=[str(exc)],
                model=llm_response.model,
                prompt_sha256=prompt.prompt_sha256,
                context_sha256=context.context_sha256,
            )

        telemetry.validation_ms = (
            time.perf_counter() - t0
        ) * 1000

        cited_companies = {
            source.ticker for source in sources
        }

        missing_companies = [
            ticker for ticker in tickers
            if ticker not in cited_companies
        ]

        limitations = list(context.warnings)

        if missing_companies:

            limitations.append(
                "No cited evidence for: "
                + ", ".join(missing_companies)
            )

        if generated.insufficient_evidence:

            limitations.append(
                "The model reported insufficient evidence."
            )

        insufficient = (
            generated.insufficient_evidence
            or context.insufficient_context
            or bool(missing_companies)
            or not claims
        )

        status = (
            "insufficient_evidence"
            if not claims
            else "partial"
            if insufficient
            else "success"
        )

        return finish(
            status,
            render_claims(claims),
            claims=claims,
            sources=sources,
            limitations=list(dict.fromkeys(limitations)),
            insufficient_evidence=insufficient,
            model=llm_response.model,
            prompt_sha256=prompt.prompt_sha256,
            context_sha256=context.context_sha256,
        )
