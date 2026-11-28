
import logging
import re
import time

import numpy as np
import pandas as pd

from rank_bm25 import BM25Okapi

from config.settings import (
    BM25_K1,
    BM25_B,
    SPARSE_CANDIDATE_K,
)

from rag.retriever import (
    RetrievalFilters,
    apply_metadata_filters,
    deduplicate_results,
)


logger = logging.getLogger(__name__)


# ==========================================
# FINANCIAL TOKENIZATION
# ==========================================

def tokenize_financial_text(text: str) -> list[str]:

    if not isinstance(text, str):
        return []

    text = text.lower()

    tokens = re.findall(
        r"[a-z0-9]+(?:[.,/-][a-z0-9]+)*%?",
        text
    )

    return tokens


# ==========================================
# BM25 FINANCIAL RETRIEVER
# ==========================================

class FinancialSparseRetriever:

    def __init__(
        self,
        metadata: pd.DataFrame,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ):

        if metadata.empty:
            raise ValueError(
                "Metadata cannot be empty"
            )

        required = {
            "chunk_id",
            "document_id",
            "text",
            "vector_id",
        }

        if not required.issubset(metadata.columns):
            raise ValueError(
                "Missing required metadata columns"
            )

        self.metadata = (
            metadata.copy()
            .reset_index(drop=True)
        )

        if not self.metadata["chunk_id"].is_unique:
            raise ValueError(
                "Duplicate chunk IDs"
            )

        start = time.perf_counter()

        self.tokenized_corpus = [

            tokenize_financial_text(text)

            for text in self.metadata["text"]
        ]

        if not any(self.tokenized_corpus):
            raise ValueError(
                "Tokenized corpus is empty"
            )

        self.index = BM25Okapi(
            self.tokenized_corpus,
            k1=k1,
            b=b
        )

        self.k1 = k1

        self.b = b

        self.build_time_seconds = (
            time.perf_counter() - start
        )

        logger.info(
            "BM25 index built: %s documents "
            "in %.3f seconds",
            len(self.metadata),
            self.build_time_seconds
        )

    # ======================================
    # KEYWORD SEARCH
    # ======================================

    def search(
        self,
        query: str,
        filters: RetrievalFilters | None = None,
        top_k: int = SPARSE_CANDIDATE_K,
        deduplicate: bool = True,
    ) -> pd.DataFrame:

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string"
            )

        query_tokens = tokenize_financial_text(
            query
        )

        if not query_tokens:
            raise ValueError(
                "Query contains no searchable terms"
            )

        filters = filters or RetrievalFilters()

        candidates = apply_metadata_filters(
            self.metadata,
            filters
        )

        if candidates.empty:

            return candidates.assign(
                bm25_score=pd.Series(dtype=float),
                sparse_rank=pd.Series(dtype=int)
            )

        candidate_positions = (
            candidates.index.to_numpy()
        )

        scores = self.index.get_batch_scores(
            query_tokens,
            candidate_positions.tolist()
        )

        results = candidates.copy()

        results["bm25_score"] = np.asarray(
            scores,
            dtype=np.float64
        )

        # Require at least one actual matching term.
        # BM25 scores can sometimes be negative.

        query_terms = set(query_tokens)

        matching = [

            bool(
                query_terms.intersection(
                    self.tokenized_corpus[position]
                )
            )

            for position in candidate_positions
        ]

        results = results.loc[matching]

        results = results.sort_values(

            by=["bm25_score", "vector_id"],

            ascending=[False, True]
        )

        if deduplicate:

            results = deduplicate_results(
                results
            )

        results = results.head(top_k).copy()

        results["sparse_rank"] = np.arange(
            1,
            len(results) + 1
        )

        return results.reset_index(drop=True)

    # ======================================
    # INDEX INFORMATION
    # ======================================

    def get_index_info(self) -> dict:

        return {

            "algorithm": "BM25Okapi",

            "total_chunks": len(self.metadata),

            "vocabulary_size": len(
                self.index.idf
            ),

            "average_document_length": round(
                self.index.avgdl,
                2
            ),

            "k1": self.k1,

            "b": self.b,

            "build_time_seconds": round(
                self.build_time_seconds,
                4
            ),
        }
