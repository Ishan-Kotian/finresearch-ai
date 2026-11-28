
import json
import logging
import time

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from pydantic import BaseModel, Field

from config.settings import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    EMBEDDING_CORPUS_PATH,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    VECTOR_METADATA_PATH,
    INDEX_MANIFEST_PATH,
    RETRIEVAL_TOP_K,
    RETRIEVAL_MAX_TOP_K,
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_DEDUPLICATE,
    VERIFY_INDEX_CHECKSUMS,
)

from rag.embeddings import FinancialEmbeddingEngine
from rag.vector_store import FinancialVectorStore
from rag.build_index import calculate_file_hash


logger = logging.getLogger(__name__)


# ==========================================
# RETRIEVAL FILTERS
# ==========================================

class RetrievalFilters(BaseModel):

    tickers: Optional[list[str]] = None

    forms: Optional[list[str]] = None

    sections: Optional[list[str]] = None

    start_date: Optional[date] = None

    end_date: Optional[date] = None


# ==========================================
# STRUCTURED FINANCIAL EVIDENCE
# ==========================================

class FinancialEvidence(BaseModel):

    rank: int

    chunk_id: str

    parent_chunk_id: str

    document_id: str

    ticker: str

    form: str

    filing_date: str

    report_date: Optional[str] = None

    section_name: str

    similarity_score: float

    text: str

    source_url: str


# ==========================================
# STRUCTURED RETRIEVAL RESPONSE
# ==========================================

class RetrievalResponse(BaseModel):

    query: str

    filters: RetrievalFilters

    total_candidates: int

    total_results: int

    embedding_latency_ms: float

    search_latency_ms: float

    total_latency_ms: float

    results: list[FinancialEvidence] = Field(
        default_factory=list
    )


# ==========================================
# INDEX INTEGRITY VERIFICATION
# ==========================================

def verify_index_artifacts(
    verify_checksums: bool = True
) -> dict:

    with INDEX_MANIFEST_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    model = manifest["model"]

    if model["model_name"] != EMBEDDING_MODEL_NAME:

        raise ValueError(
            "Embedding model mismatch. Rebuild index."
        )

    if model["embedding_dimension"] != EMBEDDING_DIMENSION:

        raise ValueError(
            "Embedding dimension mismatch."
        )

    if not model["normalized"]:

        raise ValueError(
            "Index embeddings must be normalized."
        )

    artifacts = {

        "embeddings": EMBEDDINGS_PATH,

        "faiss_index": FAISS_INDEX_PATH,

        "metadata": VECTOR_METADATA_PATH,
    }

    for name, path in artifacts.items():

        if not path.exists():

            raise FileNotFoundError(path)

        expected = manifest["artifacts"][name]

        if path.stat().st_size != expected["size_bytes"]:

            raise ValueError(
                f"Artifact size mismatch: {name}"
            )

        if verify_checksums:

            actual_hash = calculate_file_hash(path)

            if actual_hash != expected["sha256"]:

                raise ValueError(
                    f"Checksum mismatch: {name}"
                )

    if verify_checksums and EMBEDDING_CORPUS_PATH.exists():

        corpus_hash = calculate_file_hash(
            EMBEDDING_CORPUS_PATH
        )

        if corpus_hash != manifest["corpus_sha256"]:

            raise ValueError(
                "Corpus changed. Rebuild vector index."
            )

    return manifest


# ==========================================
# METADATA FILTERING
# ==========================================

def apply_metadata_filters(
    metadata: pd.DataFrame,
    filters: RetrievalFilters
) -> pd.DataFrame:

    mask = pd.Series(
        True,
        index=metadata.index
    )

    if filters.tickers is not None:

        tickers = [
            ticker.strip().upper()
            for ticker in filters.tickers
        ]

        mask &= (
            metadata["ticker"]
            .str.upper()
            .isin(tickers)
        )

    if filters.forms is not None:

        forms = [
            form.strip().upper()
            for form in filters.forms
        ]

        mask &= (
            metadata["form"]
            .str.upper()
            .isin(forms)
        )

    if filters.sections is not None:

        sections = [
            section.strip().lower()
            for section in filters.sections
        ]

        mask &= (
            metadata["section_name"]
            .str.lower()
            .isin(sections)
        )

    if (
        filters.start_date
        and filters.end_date
        and filters.start_date > filters.end_date
    ):

        raise ValueError(
            "Start date cannot exceed end date."
        )

    filing_dates = pd.to_datetime(
        metadata["filing_date"],
        errors="coerce",
        utc=True
    )

    if filters.start_date:

        mask &= (
            filing_dates.dt.date
            >= filters.start_date
        )

    if filters.end_date:

        mask &= (
            filing_dates.dt.date
            <= filters.end_date
        )

    return metadata.loc[mask].copy()


# ==========================================
# EVIDENCE DEDUPLICATION
# ==========================================

def deduplicate_results(
    results: pd.DataFrame
) -> pd.DataFrame:

    results = results.copy()

    results["_normalized_text"] = (
        results["text"]
        .str.lower()
        .str.replace(
            r"\s+",
            " ",
            regex=True
        )
        .str.strip()
    )

    # Preserve the same disclosure when it
    # belongs to different companies or filings.

    results = results.drop_duplicates(

        subset=[
            "document_id",
            "_normalized_text"
        ],

        keep="first"
    )

    return results.drop(
        columns=["_normalized_text"]
    )


# ==========================================
# FINANCIAL RETRIEVER
# ==========================================

class FinancialRetriever:

    def __init__(
        self,
        verify_checksums: bool = VERIFY_INDEX_CHECKSUMS
    ):

        self.manifest = verify_index_artifacts(
            verify_checksums
        )

        self.store = FinancialVectorStore.load(
            FAISS_INDEX_PATH,
            VECTOR_METADATA_PATH
        )

        self.embeddings = np.load(
            EMBEDDINGS_PATH,
            allow_pickle=False,
            mmap_mode="r"
        )

        self.metadata = self.store.metadata

        expected_shape = (
            self.store.index.ntotal,
            EMBEDDING_DIMENSION
        )

        if self.embeddings.shape != expected_shape:

            raise ValueError(
                "Embedding matrix shape mismatch."
            )

        if self.embeddings.dtype != np.float32:

            raise ValueError(
                "Expected float32 embeddings."
            )

        if self.store.dimension != EMBEDDING_DIMENSION:

            raise ValueError(
                "FAISS dimension mismatch."
            )

        if self.store.index.ntotal != self.manifest["total_chunks"]:

            raise ValueError(
                "Manifest vector count mismatch."
            )

        self.engine = FinancialEmbeddingEngine()

        if self.engine.dimension != self.store.dimension:

            raise ValueError(
                "Query and index dimensions differ."
            )

        logger.info(
            "Financial retriever initialized "
            "with %s vectors",
            len(self.metadata)
        )

    # ======================================
    # AVAILABLE METADATA
    # ======================================

    def get_available_filters(self) -> dict:

        return {

            "tickers": sorted(
                self.metadata["ticker"]
                .dropna()
                .unique()
                .tolist()
            ),

            "forms": sorted(
                self.metadata["form"]
                .dropna()
                .unique()
                .tolist()
            ),

            "sections": sorted(
                self.metadata["section_name"]
                .dropna()
                .unique()
                .tolist()
            ),

            "earliest_filing": str(
                self.metadata["filing_date"].min()
            ),

            "latest_filing": str(
                self.metadata["filing_date"].max()
            ),
        }

    # ======================================
    # MAIN RETRIEVAL METHOD
    # ======================================

    def retrieve(
        self,
        query: str,
        filters: Optional[RetrievalFilters] = None,
        top_k: int = RETRIEVAL_TOP_K,
        min_similarity: float = RETRIEVAL_MIN_SIMILARITY,
        deduplicate: bool = RETRIEVAL_DEDUPLICATE,
    ) -> RetrievalResponse:

        pipeline_start = time.perf_counter()

        if not isinstance(query, str) or not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        query = query.strip()

        if not 1 <= top_k <= RETRIEVAL_MAX_TOP_K:

            raise ValueError(
                f"top_k must be between 1 "
                f"and {RETRIEVAL_MAX_TOP_K}"
            )

        if not -1 <= min_similarity <= 1:

            raise ValueError(
                "Similarity threshold must be "
                "between -1 and 1."
            )

        filters = filters or RetrievalFilters()

        # STEP 1: Filter candidate documents.

        candidates = apply_metadata_filters(
            self.metadata,
            filters
        )

        total_candidates = len(candidates)

        if candidates.empty:

            return RetrievalResponse(

                query=query,

                filters=filters,

                total_candidates=0,

                total_results=0,

                embedding_latency_ms=0,

                search_latency_ms=0,

                total_latency_ms=round(
                    (
                        time.perf_counter()
                        - pipeline_start
                    ) * 1000,
                    3
                ),

                results=[]
            )

        # STEP 2: Generate query embedding.

        embedding_start = time.perf_counter()

        query_vector = self.engine.embed_query(
            query
        )

        embedding_latency = (
            time.perf_counter()
            - embedding_start
        ) * 1000

        # STEP 3: Rank eligible candidates.

        search_start = time.perf_counter()

        if total_candidates == len(self.metadata):

            # Unfiltered exact FAISS search.

            ranked = self.store.search(

                query_vector,

                top_k=total_candidates
            )

        else:

            # Exact scoring over filtered vectors.
            # Prevents losing relevant documents
            # through post-search filtering.

            vector_ids = candidates[
                "vector_id"
            ].to_numpy(dtype=np.int64)

            candidate_vectors = self.embeddings[
                vector_ids
            ]

            scores = (
                candidate_vectors
                @ query_vector.reshape(-1)
            )

            ranked = candidates.copy()

            ranked["similarity_score"] = scores

            ranked = ranked.sort_values(

                by=[
                    "similarity_score",
                    "vector_id"
                ],

                ascending=[False, True]
            )

        # STEP 4: Apply similarity threshold.

        ranked = ranked.loc[
            ranked["similarity_score"]
            >= min_similarity
        ].copy()

        # STEP 5: Remove duplicate evidence.

        if deduplicate:

            ranked = deduplicate_results(
                ranked
            )

        ranked = ranked.head(top_k)

        # STEP 6: Construct structured evidence.

        evidence = []

        for rank, (_, row) in enumerate(
            ranked.iterrows(),
            start=1
        ):

            report_date = row.get("report_date")

            if pd.isna(report_date):

                report_date = None

            else:

                report_date = str(report_date)

            evidence.append(

                FinancialEvidence(

                    rank=rank,

                    chunk_id=str(row["chunk_id"]),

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

                    similarity_score=round(
                        float(
                            row["similarity_score"]
                        ),
                        6
                    ),

                    text=str(row["text"]),

                    source_url=str(
                        row["source_url"]
                    ),
                )
            )

        search_latency = (
            time.perf_counter()
            - search_start
        ) * 1000

        total_latency = (
            time.perf_counter()
            - pipeline_start
        ) * 1000

        return RetrievalResponse(

            query=query,

            filters=filters,

            total_candidates=total_candidates,

            total_results=len(evidence),

            embedding_latency_ms=round(
                embedding_latency,
                3
            ),

            search_latency_ms=round(
                search_latency,
                3
            ),

            total_latency_ms=round(
                total_latency,
                3
            ),

            results=evidence
        )
