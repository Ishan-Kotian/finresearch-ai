import time

from pydantic import BaseModel

from config.settings import (
    RERANKER_CANDIDATE_K,
    RERANKER_TOP_K,
    RETRIEVAL_MAX_TOP_K,
)

from rag.retriever import RetrievalFilters

from rag.hybrid_retriever import (
    FinancialHybridRetriever,
)

from rag.reranker import (
    FinancialReranker,
    RerankedEvidence,
)


class ResearchRetrievalResponse(BaseModel):

    query: str
    filters: RetrievalFilters

    dense_candidates: int
    sparse_candidates: int
    fused_candidates: int
    reranked_candidates: int
    truncated_candidates: int
    total_results: int

    hybrid_latency_ms: float
    reranking_latency_ms: float
    total_latency_ms: float

    results: list[RerankedEvidence]


class FinancialResearchRetriever:

    def __init__(
        self,
        hybrid_retriever=None,
        reranker=None,
    ):

        self.hybrid = (
            hybrid_retriever
            if hybrid_retriever is not None
            else FinancialHybridRetriever()
        )

        self.reranker = (
            reranker
            if reranker is not None
            else FinancialReranker()
        )

    def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        candidate_k: int = RERANKER_CANDIDATE_K,
        top_k: int = RERANKER_TOP_K,
    ) -> ResearchRetrievalResponse:

        start = time.perf_counter()

        if not 1 <= top_k <= candidate_k:
            raise ValueError(
                "top_k must be between 1 and candidate_k"
            )

        if candidate_k > RETRIEVAL_MAX_TOP_K:
            raise ValueError(
                "Too many reranking candidates"
            )

        filters = filters or RetrievalFilters()

        # Step 1: Hybrid retrieval

        hybrid_response = self.hybrid.retrieve(
            query=query,
            filters=filters,
            top_k=candidate_k,
        )

        # Step 2: Cross-encoder reranking

        reranked_response = self.reranker.rerank(
            query=query,
            candidates=hybrid_response.results,
            top_k=top_k,
        )

        # Step 3: Calculate end-to-end latency

        total_latency = (
            time.perf_counter() - start
        ) * 1000

        # Step 4: Return structured evidence

        return ResearchRetrievalResponse(
            query=query,
            filters=filters,

            dense_candidates=(
                hybrid_response.dense_candidates
            ),

            sparse_candidates=(
                hybrid_response.sparse_candidates
            ),

            fused_candidates=(
                hybrid_response.fused_candidates
            ),

            reranked_candidates=(
                reranked_response.total_candidates
            ),

            truncated_candidates=(
                reranked_response.truncated_candidates
            ),

            total_results=(
                reranked_response.total_results
            ),

            hybrid_latency_ms=(
                hybrid_response.total_latency_ms
            ),

            reranking_latency_ms=(
                reranked_response.reranking_latency_ms
            ),

            total_latency_ms=round(
                total_latency, 3
            ),

            results=reranked_response.results,
        )
