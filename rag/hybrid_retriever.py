
import logging
import time

from collections import defaultdict

import pandas as pd

from pydantic import BaseModel, Field

from config.settings import (
    DENSE_CANDIDATE_K,
    SPARSE_CANDIDATE_K,
    DENSE_WEIGHT,
    SPARSE_WEIGHT,
    RRF_K,
    HYBRID_TOP_K,
    RETRIEVAL_MAX_TOP_K,
)

from rag.retriever import (
    FinancialRetriever,
    FinancialEvidence,
    RetrievalFilters,
    deduplicate_results,
)

from rag.sparse_retriever import (
    FinancialSparseRetriever
)


logger = logging.getLogger(__name__)


# ==========================================
# STRUCTURED HYBRID EVIDENCE
# ==========================================

class HybridEvidence(BaseModel):

    rank: int

    chunk_id: str

    parent_chunk_id: str

    document_id: str

    ticker: str

    form: str

    filing_date: str

    report_date: str | None = None

    section_name: str

    text: str

    source_url: str

    dense_rank: int | None = None

    sparse_rank: int | None = None

    dense_score: float | None = None

    bm25_score: float | None = None

    rrf_score: float


class HybridResponse(BaseModel):

    query: str

    filters: RetrievalFilters

    dense_candidates: int

    sparse_candidates: int

    fused_candidates: int

    total_results: int

    dense_latency_ms: float

    sparse_latency_ms: float

    fusion_latency_ms: float

    total_latency_ms: float

    results: list[HybridEvidence] = Field(
        default_factory=list
    )


# ==========================================
# RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    k: int = RRF_K,
    dense_weight: float = DENSE_WEIGHT,
    sparse_weight: float = SPARSE_WEIGHT,
) -> dict[str, float]:

    if k <= 0:
        raise ValueError(
            "RRF constant must be positive"
        )

    if dense_weight < 0 or sparse_weight < 0:
        raise ValueError(
            "Weights cannot be negative"
        )

    if dense_weight + sparse_weight == 0:
        raise ValueError(
            "At least one weight must be positive"
        )

    scores = defaultdict(float)

    dense_ids = list(
        dict.fromkeys(dense_ids)
    )

    sparse_ids = list(
        dict.fromkeys(sparse_ids)
    )

    if dense_weight > 0:

        for rank, chunk_id in enumerate(
            dense_ids,
            start=1
        ):

            scores[chunk_id] += (
                dense_weight / (k + rank)
            )

    if sparse_weight > 0:

        for rank, chunk_id in enumerate(
            sparse_ids,
            start=1
        ):

            scores[chunk_id] += (
                sparse_weight / (k + rank)
            )

    return dict(
        sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                item[0]
            )
        )
    )


# ==========================================
# HYBRID FINANCIAL RETRIEVER
# ==========================================

class FinancialHybridRetriever:

    def __init__(
        self,
        dense_retriever=None
    ):

        self.dense = (
            dense_retriever
            if dense_retriever is not None
            else FinancialRetriever()
        )

        self.sparse = FinancialSparseRetriever(
            self.dense.metadata
        )

        self.metadata = (
            self.dense.metadata
            .set_index("chunk_id", drop=False)
        )

        logger.info(
            "Hybrid financial retriever initialized"
        )

    # ======================================
    # HYBRID SEARCH
    # ======================================

    def retrieve(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        top_k: int = HYBRID_TOP_K,
        dense_k: int = DENSE_CANDIDATE_K,
        sparse_k: int = SPARSE_CANDIDATE_K,
        dense_weight: float = DENSE_WEIGHT,
        sparse_weight: float = SPARSE_WEIGHT,
        rrf_k: int = RRF_K,
    ) -> HybridResponse:

        start = time.perf_counter()

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if not 1 <= top_k <= RETRIEVAL_MAX_TOP_K:
            raise ValueError(
                "Invalid top_k"
            )

        if not 1 <= dense_k <= RETRIEVAL_MAX_TOP_K:
            raise ValueError(
                "Invalid dense candidate count"
            )

        if sparse_k <= 0:
            raise ValueError(
                "Invalid sparse candidate count"
            )

        filters = filters or RetrievalFilters()

        # STEP 1: Dense retrieval.

        dense_start = time.perf_counter()

        dense_response = self.dense.retrieve(

            query=query,

            filters=filters,

            top_k=dense_k,

            deduplicate=True
        )

        dense_latency = (
            time.perf_counter() - dense_start
        ) * 1000

        dense_results = dense_response.results

        dense_ids = [
            result.chunk_id
            for result in dense_results
        ]

        dense_map = {
            result.chunk_id: result
            for result in dense_results
        }

        # STEP 2: BM25 retrieval.

        sparse_start = time.perf_counter()

        sparse_results = self.sparse.search(

            query=query,

            filters=filters,

            top_k=sparse_k
        )

        sparse_latency = (
            time.perf_counter() - sparse_start
        ) * 1000

        sparse_ids = (
            sparse_results["chunk_id"].tolist()
        )

        sparse_map = {

            row["chunk_id"]: row

            for _, row in sparse_results.iterrows()
        }

        # STEP 3: Reciprocal Rank Fusion.

        fusion_start = time.perf_counter()

        fused_scores = reciprocal_rank_fusion(

            dense_ids=dense_ids,

            sparse_ids=sparse_ids,

            k=rrf_k,

            dense_weight=dense_weight,

            sparse_weight=sparse_weight
        )

        evidence = []

        if fused_scores:

            ranked = self.metadata.loc[
                list(fused_scores)
            ].copy()

            ranked["rrf_score"] = [
                fused_scores[chunk_id]
                for chunk_id in ranked["chunk_id"]
            ]

            ranked = deduplicate_results(
                ranked
            )

            ranked = ranked.head(top_k)

            # STEP 4: Construct evidence objects.

            for rank, (_, row) in enumerate(
                ranked.iterrows(),
                start=1
            ):

                chunk_id = row["chunk_id"]

                dense_item = dense_map.get(
                    chunk_id
                )

                sparse_item = sparse_map.get(
                    chunk_id
                )

                report_date = row.get(
                    "report_date"
                )

                if pd.isna(report_date):
                    report_date = None
                else:
                    report_date = str(report_date)

                evidence.append(

                    HybridEvidence(

                        rank=rank,

                        chunk_id=chunk_id,

                        parent_chunk_id=str(
                            row["parent_chunk_id"]
                        ),

                        document_id=str(
                            row["document_id"]
                        ),

                        ticker=str(row["ticker"]),

                        form=str(row["form"]),

                        filing_date=str(
                            row["filing_date"]
                        ),

                        report_date=report_date,

                        section_name=str(
                            row["section_name"]
                        ),

                        text=str(row["text"]),

                        source_url=str(
                            row["source_url"]
                        ),

                        dense_rank=(
                            dense_item.rank
                            if dense_item is not None
                            else None
                        ),

                        sparse_rank=(
                            int(
                                sparse_item["sparse_rank"]
                            )
                            if sparse_item is not None
                            else None
                        ),

                        dense_score=(
                            dense_item.similarity_score
                            if dense_item is not None
                            else None
                        ),

                        bm25_score=(
                            float(
                                sparse_item["bm25_score"]
                            )
                            if sparse_item is not None
                            else None
                        ),

                        rrf_score=round(
                            fused_scores[chunk_id],
                            8
                        ),
                    )
                )

        fusion_latency = (
            time.perf_counter() - fusion_start
        ) * 1000

        total_latency = (
            time.perf_counter() - start
        ) * 1000

        return HybridResponse(

            query=query,

            filters=filters,

            dense_candidates=len(dense_results),

            sparse_candidates=len(sparse_results),

            fused_candidates=len(fused_scores),

            total_results=len(evidence),

            dense_latency_ms=round(
                dense_latency, 3
            ),

            sparse_latency_ms=round(
                sparse_latency, 3
            ),

            fusion_latency_ms=round(
                fusion_latency, 3
            ),

            total_latency_ms=round(
                total_latency, 3
            ),

            results=evidence
        )
