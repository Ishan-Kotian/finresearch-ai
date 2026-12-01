import hashlib
import json
import time

from collections import Counter

from pydantic import BaseModel, Field

from config.settings import (
    RESEARCH_CONTEXT_BUILDER_VERSION,
)

from research.schemas import ResearchEvidence

from research.retrieval_router import (
    RoutedRetrievalResponse,
)

from research.token_budget import (
    FinancialTokenCounter,
    TokenBudget,
    calculate_token_budget,
)


class ContextEvidence(BaseModel):

    evidence: ResearchEvidence

    token_count: int = Field(ge=0)

    text_sha256: str


class FinancialContext(BaseModel):

    question: str

    tickers: list[str]

    selected_evidence: list[ContextEvidence] = Field(
        default_factory=list
    )

    excluded_evidence_ids: list[str] = Field(
        default_factory=list
    )

    missing_companies: list[str] = Field(
        default_factory=list
    )

    company_distribution: dict[str, int] = Field(
        default_factory=dict
    )

    serialized_context: str

    context_sha256: str

    budget: TokenBudget

    context_tokens: int = Field(ge=0)

    unused_evidence_tokens: int = Field(ge=0)

    total_retrieved: int = Field(ge=0)

    total_selected: int = Field(ge=0)

    insufficient_context: bool = False

    warnings: list[str] = Field(
        default_factory=list
    )

    latency_ms: float = Field(ge=0)

    version: str = RESEARCH_CONTEXT_BUILDER_VERSION


def hash_text(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def serialize_evidence(
    evidence: list[ResearchEvidence],
) -> str:

    records = []

    for item in evidence:

        records.append({
            "evidence_id": item.evidence_id,
            "ticker": item.ticker,
            "document_type": item.form,
            "filing_date": item.filing_date,
            "section": item.section_name,
            "source_url": item.source_url,
            "passage": item.text,
        })

    return json.dumps(
        records,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def validate_evidence(
    evidence: list[ResearchEvidence],
    tickers: list[str],
) -> None:

    ids = set()

    chunks = set()

    for item in evidence:

        if item.evidence_id in ids:

            raise ValueError(
                "Duplicate evidence ID"
            )

        if item.chunk_id in chunks:

            raise ValueError(
                "Duplicate chunk ID"
            )

        if item.ticker not in tickers:

            raise ValueError(
                "Unexpected evidence company"
            )

        if not item.text.strip():

            raise ValueError(
                "Empty evidence passage"
            )

        ids.add(item.evidence_id)

        chunks.add(item.chunk_id)


def prioritize_evidence(
    evidence: list[ResearchEvidence],
    tickers: list[str],
) -> list[ResearchEvidence]:

    groups = {
        ticker: []
        for ticker in tickers
    }

    for item in sorted(
        evidence,
        key=lambda item: item.retrieval_rank,
    ):

        groups[item.ticker].append(item)

    output = []

    depth = max(
        (
            len(items)
            for items in groups.values()
        ),
        default=0,
    )

    for index in range(depth):

        for ticker in tickers:

            items = groups[ticker]

            if index < len(items):

                output.append(items[index])

    return output


class FinancialContextBuilder:

    def __init__(
        self,
        token_counter=None,
    ):

        self.token_counter = (
            token_counter
            if token_counter is not None
            else FinancialTokenCounter()
        )

    def build(
        self,
        retrieval: RoutedRetrievalResponse,
    ) -> FinancialContext:

        start = time.perf_counter()

        warnings = list(retrieval.warnings)

        validate_evidence(
            retrieval.results,
            retrieval.tickers,
        )

        question_tokens = (
            self.token_counter.count_tokens(
                retrieval.question
            )
        )

        budget = calculate_token_budget(
            question_tokens=question_tokens,
        )

        prioritized = prioritize_evidence(
            retrieval.results,
            retrieval.tickers,
        )

        selected = []

        excluded = []

        for item in prioritized:

            candidate = selected + [item]

            candidate_context = (
                serialize_evidence(candidate)
            )

            candidate_tokens = (
                self.token_counter.count_tokens(
                    candidate_context
                )
            )

            if (
                candidate_tokens
                <= budget.available_evidence_tokens
            ):

                selected.append(item)

            else:

                excluded.append(
                    item.evidence_id
                )

        serialized = (
            serialize_evidence(selected)
            if selected
            else ""
        )

        context_tokens = (
            self.token_counter.count_tokens(
                serialized
            )
        )

        if (
            context_tokens
            > budget.available_evidence_tokens
        ):

            raise RuntimeError(
                "Evidence context exceeds token budget"
            )

        distribution = Counter(
            item.ticker
            for item in selected
        )

        missing = [
            ticker
            for ticker in retrieval.tickers
            if distribution[ticker] == 0
        ]

        if excluded:

            warnings.append(
                f"{len(excluded)} passages excluded "
                "because of the context token budget."
            )

        if missing:

            warnings.append(
                "Context contains no evidence for: "
                + ", ".join(missing)
            )

        if not selected:

            warnings.append(
                "No evidence fits the context budget."
            )

        context_evidence = [
            ContextEvidence(
                evidence=item,
                token_count=(
                    self.token_counter.count_tokens(
                        item.text
                    )
                ),
                text_sha256=hash_text(item.text),
            )
            for item in selected
        ]

        return FinancialContext(
            question=retrieval.question,
            tickers=retrieval.tickers,
            selected_evidence=context_evidence,
            excluded_evidence_ids=excluded,
            missing_companies=missing,
            company_distribution=dict(distribution),
            serialized_context=serialized,
            context_sha256=hash_text(serialized),
            budget=budget,
            context_tokens=context_tokens,
            unused_evidence_tokens=(
                budget.available_evidence_tokens
                - context_tokens
            ),
            total_retrieved=len(retrieval.results),
            total_selected=len(selected),
            insufficient_context=(
                not selected or bool(missing)
            ),
            warnings=warnings,
            latency_ms=(
                time.perf_counter() - start
            ) * 1000,
        )


def validate_context_integrity(
    context: FinancialContext,
) -> bool:

    evidence = [
        item.evidence
        for item in context.selected_evidence
    ]

    validate_evidence(
        evidence,
        context.tickers,
    )

    for item in context.selected_evidence:

        if hash_text(
            item.evidence.text
        ) != item.text_sha256:

            raise ValueError(
                "Evidence text checksum mismatch"
            )

    expected_context = (
        serialize_evidence(evidence)
        if evidence
        else ""
    )

    if (
        expected_context
        != context.serialized_context
    ):

        raise ValueError(
            "Serialized context mismatch"
        )

    if (
        hash_text(expected_context)
        != context.context_sha256
    ):

        raise ValueError(
            "Context checksum mismatch"
        )

    if context.total_selected != len(evidence):

        raise ValueError(
            "Selected evidence count mismatch"
        )

    if (
        context.context_tokens
        > context.budget.available_evidence_tokens
    ):

        raise ValueError(
            "Context token budget violation"
        )

    return True
