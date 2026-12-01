import math
import time

from threading import RLock

from pydantic import BaseModel, Field

from config.settings import (
    RESEARCH_RERANK_CANDIDATES,
)

from research.schemas import (
    ResearchMode,
    ResearchEvidence,
    ResearchIntent,
)

from research.query_understanding import (
    QueryUnderstandingResult,
)

from rag.hybrid_retriever import (
    FinancialHybridRetriever,
)

from rag.research_retriever import (
    FinancialResearchRetriever,
)


ROUTER_VERSION = "1.0.0"


class CompanyRetrievalStats(BaseModel):

    ticker: str
    allocated_passages: int
    retrieved_passages: int
    latency_ms: float = Field(ge=0)


class RoutedRetrievalResponse(BaseModel):

    question: str

    mode: ResearchMode

    tickers: list[str]

    requested_passages: int

    total_results: int

    results: list[ResearchEvidence] = Field(
        default_factory=list
    )

    company_statistics: list[
        CompanyRetrievalStats
    ] = Field(default_factory=list)

    missing_companies: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    total_latency_ms: float = Field(ge=0)

    router_version: str = ROUTER_VERSION


def allocate_evidence_budget(
    tickers: list[str],
    top_k: int,
) -> dict[str, int]:

    if not tickers:

        raise ValueError(
            "At least one company is required"
        )

    if len(tickers) != len(set(tickers)):

        raise ValueError(
            "Duplicate company tickers"
        )

    if top_k < len(tickers):

        raise ValueError(
            "Evidence budget must be at least "
            "the number of companies"
        )

    base, remainder = divmod(
        top_k,
        len(tickers),
    )

    return {
        ticker: base + int(i < remainder)
        for i, ticker in enumerate(tickers)
    }


def get_retrieval_score(
    result,
    mode: ResearchMode,
) -> float | None:

    if mode == ResearchMode.DEEP:

        value = getattr(
            result,
            "reranker_score",
            None,
        )

    else:

        value = getattr(
            result,
            "rrf_score",
            None,
        )

    if value is None:

        return None

    value = float(value)

    if not math.isfinite(value):

        raise ValueError(
            "Non-finite retrieval score"
        )

    return value


def interleave_company_results(
    company_results: dict[str, list],
    top_k: int,
) -> list:

    if top_k < 1:

        raise ValueError(
            "top_k must be positive"
        )

    output = []

    seen = set()

    max_depth = max(
        (
            len(results)
            for results in company_results.values()
        ),
        default=0,
    )

    for depth in range(max_depth):

        for results in company_results.values():

            if depth >= len(results):

                continue

            result = results[depth]

            if result.chunk_id in seen:

                continue

            output.append(result)

            seen.add(result.chunk_id)

            if len(output) == top_k:

                return output

    return output


def build_research_evidence(
    results: list,
    mode: ResearchMode,
) -> list[ResearchEvidence]:

    evidence = []

    for rank, result in enumerate(
        results,
        start=1,
    ):

        evidence.append(
            ResearchEvidence(
                evidence_id=f"E{rank:03d}",
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                ticker=result.ticker,
                form=result.form,
                filing_date=str(
                    result.filing_date
                ),
                section_name=result.section_name,
                source_url=result.source_url,
                text=result.text,
                retrieval_rank=rank,
                retrieval_score=get_retrieval_score(
                    result,
                    mode,
                ),
            )
        )

    return evidence


class FinancialRetrievalRouter:

    def __init__(
        self,
        hybrid_retriever=None,
        deep_retriever=None,
    ):

        self._hybrid = hybrid_retriever

        self._deep = deep_retriever

        self._lock = RLock()

    def get_hybrid_retriever(self):

        with self._lock:

            if self._hybrid is None:

                self._hybrid = (
                    FinancialHybridRetriever()
                )

            return self._hybrid

    def get_deep_retriever(self):

        with self._lock:

            if self._deep is None:

                self._deep = (
                    FinancialResearchRetriever(
                        hybrid_retriever=(
                            self.get_hybrid_retriever()
                        )
                    )
                )

            return self._deep

    def get_runtime_status(self) -> dict:

        return {
            "hybrid_initialized": (
                self._hybrid is not None
            ),
            "deep_initialized": (
                self._deep is not None
            ),
            "router_version": ROUTER_VERSION,
        }

    def retrieve_company(
        self,
        plan: QueryUnderstandingResult,
        ticker: str,
        top_k: int,
    ) -> tuple[list, float]:

        start = time.perf_counter()

        filters = plan.filters.model_copy(
            update={
                "tickers": [ticker],
            }
        )

        with self._lock:

            if plan.mode == ResearchMode.FAST:

                response = (
                    self.get_hybrid_retriever()
                    .retrieve(
                        query=plan.original_question,
                        filters=filters,
                        top_k=top_k,
                    )
                )

            elif plan.mode == ResearchMode.DEEP:

                response = (
                    self.get_deep_retriever()
                    .retrieve(
                        query=plan.original_question,
                        filters=filters,
                        candidate_k=max(
                            RESEARCH_RERANK_CANDIDATES,
                            top_k,
                        ),
                        top_k=top_k,
                    )
                )

            else:

                raise ValueError(
                    f"Unsupported mode: {plan.mode}"
                )

        results = []

        seen = set()

        for item in response.results:

            if item.ticker != ticker:

                raise RuntimeError(
                    "Company filter violation: "
                    f"expected {ticker}, "
                    f"received {item.ticker}"
                )

            if (
                filters.forms
                and item.form not in filters.forms
            ):

                raise RuntimeError(
                    "Document form filter violation"
                )

            if item.chunk_id in seen:

                continue

            seen.add(item.chunk_id)

            results.append(item)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return results[:top_k], elapsed

    def retrieve(
        self,
        plan: QueryUnderstandingResult,
    ) -> RoutedRetrievalResponse:

        start = time.perf_counter()

        if plan.requires_clarification:

            raise ValueError(
                plan.clarification_reason
                or "Query requires clarification"
            )

        if plan.intent == ResearchIntent.MARKET_ANALYSIS:

            raise NotImplementedError(
                "Market-data retrieval is not "
                "connected to this SEC filing router"
            )

        allocation = allocate_evidence_budget(
            plan.tickers,
            plan.top_k,
        )

        company_results = {}

        statistics = []

        warnings = list(plan.warnings)

        for ticker, budget in allocation.items():

            results, latency = (
                self.retrieve_company(
                    plan=plan,
                    ticker=ticker,
                    top_k=budget,
                )
            )

            company_results[ticker] = results

            statistics.append(
                CompanyRetrievalStats(
                    ticker=ticker,
                    allocated_passages=budget,
                    retrieved_passages=len(results),
                    latency_ms=latency,
                )
            )

            if len(results) < budget:

                warnings.append(
                    f"{ticker}: retrieved "
                    f"{len(results)} of "
                    f"{budget} allocated passages."
                )

        combined = interleave_company_results(
            company_results,
            plan.top_k,
        )

        evidence = build_research_evidence(
            combined,
            plan.mode,
        )

        missing = [
            ticker
            for ticker, results
            in company_results.items()
            if not results
        ]

        if missing:

            warnings.append(
                "No evidence retrieved for: "
                + ", ".join(missing)
            )

        if not evidence:

            warnings.append(
                "No financial evidence retrieved."
            )

        return RoutedRetrievalResponse(
            question=plan.original_question,
            mode=plan.mode,
            tickers=plan.tickers,
            requested_passages=plan.top_k,
            total_results=len(evidence),
            results=evidence,
            company_statistics=statistics,
            missing_companies=missing,
            warnings=warnings,
            total_latency_ms=(
                time.perf_counter() - start
            ) * 1000,
        )
