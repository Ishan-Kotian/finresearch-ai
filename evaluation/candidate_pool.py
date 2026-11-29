
import hashlib
import json
import time

from datetime import datetime, timezone

import pandas as pd
from tqdm import tqdm

from config.settings import (
    EVALUATION_DIR,
    EVALUATION_QUERIES_PATH,
    EVALUATION_POOL_PATH,
    EVALUATION_LABELS_PATH,
    EVALUATION_RANKINGS_PATH,
    EVALUATION_MANIFEST_PATH,
    EVALUATION_DATASET_VERSION,
    EVALUATION_POOL_DEPTH,
    EVALUATION_RERANK_CANDIDATES,
    EVALUATION_RANDOM_SEED,
    INDEX_MANIFEST_PATH,
)

from evaluation.build_dataset import (
    EvaluationQuery,
    validate_dataset,
)

from rag.retriever import (
    FinancialRetriever,
    RetrievalFilters,
)

from rag.hybrid_retriever import (
    FinancialHybridRetriever,
)

from rag.reranker import FinancialReranker


# ==========================================
# LOAD EVALUATION QUESTIONS
# ==========================================

def load_queries():

    queries = []

    with EVALUATION_QUERIES_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            if line.strip():

                queries.append(
                    EvaluationQuery.model_validate_json(
                        line
                    )
                )

    validate_dataset(queries)

    return queries


# ==========================================
# ARTIFACT CHECKSUM
# ==========================================

def calculate_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ==========================================
# CANDIDATE POOL BUILDER
# ==========================================

class FinancialCandidatePool:

    def __init__(self):

        print("\nInitializing retrieval models...")

        self.dense = FinancialRetriever()

        self.hybrid = FinancialHybridRetriever(
            dense_retriever=self.dense
        )

        self.sparse = self.hybrid.sparse

        self.reranker = FinancialReranker()

        self.pool_depth = EVALUATION_POOL_DEPTH

        self.rerank_candidates = (
            EVALUATION_RERANK_CANDIDATES
        )

        if not (
            1 <= self.pool_depth
            <= self.rerank_candidates
            <= 50
        ):

            raise ValueError(
                "Invalid evaluation candidate configuration"
            )

        print("All retrieval models initialized")


    # ======================================
    # RETRIEVE USING ALL FOUR METHODS
    # ======================================

    def retrieve_all(self, query):

        filters = RetrievalFilters(
            tickers=[query.ticker],
            forms=query.forms,
        )

        # ----------------------------------
        # METHOD 1: DENSE RETRIEVAL
        # ----------------------------------

        dense_response = self.dense.retrieve(
            query=query.query,
            filters=filters,
            top_k=self.pool_depth,
        )

        # ----------------------------------
        # METHOD 2: SPARSE RETRIEVAL
        # ----------------------------------

        sparse_start = time.perf_counter()

        sparse_results = self.sparse.search(
            query=query.query,
            filters=filters,
            top_k=self.pool_depth,
        )

        sparse_latency = (
            time.perf_counter() - sparse_start
        ) * 1000

        # ----------------------------------
        # METHOD 3: HYBRID RETRIEVAL
        # ----------------------------------

        hybrid_response = self.hybrid.retrieve(
            query=query.query,
            filters=filters,
            top_k=self.rerank_candidates,
        )

        # ----------------------------------
        # METHOD 4: CROSS-ENCODER RERANKING
        # ----------------------------------

        reranked_response = self.reranker.rerank(
            query=query.query,
            candidates=hybrid_response.results,
            top_k=self.pool_depth,
        )

        # Convert sparse results to dictionaries

        sparse_records = (
            sparse_results.to_dict(
                orient="records"
            )
        )

        return {

            "dense": {
                "results": [
                    item.model_dump()
                    for item in dense_response.results
                ],
                "latency_ms": (
                    dense_response.total_latency_ms
                ),
                "score_field": "similarity_score",
            },

            "sparse": {
                "results": sparse_records,
                "latency_ms": sparse_latency,
                "score_field": "bm25_score",
            },

            "hybrid": {
                "results": [
                    item.model_dump()
                    for item in hybrid_response.results[
                        :self.pool_depth
                    ]
                ],
                "latency_ms": (
                    hybrid_response.total_latency_ms
                ),
                "score_field": "rrf_score",
            },

            "reranked": {
                "results": [
                    item.model_dump()
                    for item in reranked_response.results
                ],
                "latency_ms": (
                    hybrid_response.total_latency_ms
                    + reranked_response.reranking_latency_ms
                ),
                "score_field": "reranker_score",
            },

            "hybrid_candidates": {
                "results": [
                    item.model_dump()
                    for item in hybrid_response.results
                ],
                "latency_ms": (
                    hybrid_response.total_latency_ms
                ),
                "score_field": "rrf_score",
            },
        }


    # ======================================
    # BUILD POOLED DATASET
    # ======================================

    def build(self, queries):

        pooled_records = {}

        ranking_records = []

        latency_records = []

        start = time.perf_counter()

        for query in tqdm(
            queries,
            desc="Pooling financial evidence",
        ):

            retrievals = self.retrieve_all(query)

            for method, output in retrievals.items():

                latency_records.append({
                    "query_id": query.query_id,
                    "method": method,
                    "latency_ms": round(
                        output["latency_ms"],
                        3,
                    ),
                    "result_count": len(
                        output["results"]
                    ),
                })

                for rank, item in enumerate(
                    output["results"],
                    start=1,
                ):

                    if item["ticker"] != query.ticker:

                        raise ValueError(
                            "Ticker filter violation"
                        )

                    if item["form"] not in query.forms:

                        raise ValueError(
                            "Filing type filter violation"
                        )

                    chunk_id = str(
                        item["chunk_id"]
                    )

                    key = (
                        query.query_id,
                        chunk_id,
                    )

                    # Store rankings separately

                    ranking_records.append({

                        "query_id": query.query_id,

                        "ticker": query.ticker,

                        "split": query.split,

                        "method": method,

                        "rank": rank,

                        "chunk_id": chunk_id,

                        "score": float(
                            item[
                                output["score_field"]
                            ]
                        ),
                    })

                    # The additional hybrid candidate
                    # records are stored for diagnostics.
                    # They are not added to the main pool
                    # unless another method retrieved them.

                    if method == "hybrid_candidates":
                        continue

                    if key not in pooled_records:

                        pooled_records[key] = {

                            "query_id": query.query_id,

                            "query": query.query,

                            "ticker": query.ticker,

                            "category": query.category,

                            "difficulty": query.difficulty,

                            "split": query.split,

                            "expected_evidence": (
                                query.expected_evidence
                            ),

                            "chunk_id": chunk_id,

                            "parent_chunk_id": str(
                                item["parent_chunk_id"]
                            ),

                            "document_id": str(
                                item["document_id"]
                            ),

                            "form": item["form"],

                            "filing_date": str(
                                item["filing_date"]
                            ),

                            "section_name": (
                                item["section_name"]
                            ),

                            "text": item["text"],

                            "source_url": (
                                item["source_url"]
                            ),
                        }

        elapsed = time.perf_counter() - start

        pool = pd.DataFrame(
            pooled_records.values()
        )

        rankings = pd.DataFrame(
            ranking_records
        )

        latencies = pd.DataFrame(
            latency_records
        )

        if pool.empty:

            raise ValueError(
                "Candidate pool is empty"
            )

        return (
            pool,
            rankings,
            latencies,
            elapsed,
        )


# ==========================================
# VALIDATE CANDIDATE POOL
# ==========================================

def validate_pool(pool, rankings, queries):

    expected_queries = {
        query.query_id
        for query in queries
    }

    actual_queries = set(
        pool["query_id"]
    )

    if actual_queries != expected_queries:

        raise ValueError(
            "Some evaluation questions have no candidates"
        )

    if pool.duplicated(
        ["query_id", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate pooled candidates"
        )

    if rankings.duplicated(
        ["query_id", "method", "chunk_id"]
    ).any():

        raise ValueError(
            "Duplicate retrieval rankings"
        )

    if rankings.duplicated(
        ["query_id", "method", "rank"]
    ).any():

        raise ValueError(
            "Duplicate ranking positions"
        )

    if pool["text"].isna().any():

        raise ValueError(
            "Missing evidence text"
        )

    if pool["text"].str.strip().eq("").any():

        raise ValueError(
            "Empty evidence text"
        )

    if pool["source_url"].isna().any():

        raise ValueError(
            "Missing SEC source URL"
        )

    main_rankings = rankings[
        rankings["method"] != "hybrid_candidates"
    ]

    ranking_keys = set(
        zip(
            main_rankings["query_id"],
            main_rankings["chunk_id"],
        )
    )

    pool_keys = set(
        zip(
            pool["query_id"],
            pool["chunk_id"],
        )
    )

    if ranking_keys != pool_keys:

        raise ValueError(
            "Candidate pool and rankings do not match"
        )

    return True


# ==========================================
# SAVE EVALUATION ARTIFACTS
# ==========================================

def save_artifacts(
    pool,
    rankings,
    latencies,
    elapsed,
):

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pool = pool.sort_values(
        ["query_id", "chunk_id"]
    ).reset_index(drop=True)

    rankings = rankings.sort_values(
        ["query_id", "method", "rank"]
    ).reset_index(drop=True)

    pool.to_parquet(
        EVALUATION_POOL_PATH,
        index=False,
    )

    rankings.to_parquet(
        EVALUATION_RANKINGS_PATH,
        index=False,
    )

    latency_path = (
        EVALUATION_DIR
        / "retrieval_latencies.parquet"
    )

    latencies.to_parquet(
        latency_path,
        index=False,
    )

    # --------------------------------------
    # BLIND ANNOTATION DATASET
    # --------------------------------------

    annotation = pool.sample(
        frac=1,
        random_state=EVALUATION_RANDOM_SEED,
    ).sort_values(
        "query_id",
        kind="stable",
    ).reset_index(drop=True)

    annotation.insert(
        0,
        "annotation_id",
        [
            f"ANN-{index:05d}"
            for index in range(
                1,
                len(annotation) + 1,
            )
        ],
    )

    annotation["relevance"] = pd.Series(
        pd.NA,
        index=annotation.index,
        dtype="Int64",
    )

    annotation["annotator_notes"] = ""

    annotation.to_csv(
        EVALUATION_LABELS_PATH,
        index=False,
        encoding="utf-8",
    )

    # --------------------------------------
    # EVALUATION MANIFEST
    # --------------------------------------

    main_rankings = rankings[
        rankings["method"] != "hybrid_candidates"
    ]

    counts = pool.groupby(
        "query_id"
    ).size()

    method_statistics = {}

    for method, group in latencies.groupby(
        "method"
    ):

        method_statistics[method] = {

            "total_requests": int(len(group)),

            "mean_latency_ms": round(
                float(
                    group["latency_ms"].mean()
                ),
                3,
            ),

            "p95_latency_ms": round(
                float(
                    group["latency_ms"].quantile(0.95)
                ),
                3,
            ),

            "total_results": int(
                group["result_count"].sum()
            ),

            "empty_results": int(
                group["result_count"].eq(0).sum()
            ),
        }

    manifest = {

        "dataset_version": (
            EVALUATION_DATASET_VERSION
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_queries": int(
            pool["query_id"].nunique()
        ),

        "total_ranking_records": int(
            len(main_rankings)
        ),

        "hybrid_candidate_records": int(
            rankings["method"]
            .eq("hybrid_candidates")
            .sum()
        ),

        "unique_pooled_candidates": int(
            len(pool)
        ),

        "duplicates_removed": int(
            len(main_rankings) - len(pool)
        ),

        "average_candidates_per_query": round(
            float(counts.mean()),
            2,
        ),

        "minimum_candidates_per_query": int(
            counts.min()
        ),

        "maximum_candidates_per_query": int(
            counts.max()
        ),

        "pool_depth": EVALUATION_POOL_DEPTH,

        "reranking_candidates": (
            EVALUATION_RERANK_CANDIDATES
        ),

        "total_processing_seconds": round(
            elapsed,
            3,
        ),

        "method_statistics": method_statistics,

        "source_index_sha256": calculate_hash(
            INDEX_MANIFEST_PATH
        ),

        "artifacts": {

            "queries_sha256": calculate_hash(
                EVALUATION_QUERIES_PATH
            ),

            "pool_sha256": calculate_hash(
                EVALUATION_POOL_PATH
            ),

            "rankings_sha256": calculate_hash(
                EVALUATION_RANKINGS_PATH
            ),

            "initial_labels_sha256": calculate_hash(
                EVALUATION_LABELS_PATH
            ),
        },
    }

    EVALUATION_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nCANDIDATE POOLING RESULTS")
    print("=" * 65)

    print(
        json.dumps(manifest, indent=2)
    )

    print("\nGenerated artifacts:")

    for path in [
        EVALUATION_POOL_PATH,
        EVALUATION_RANKINGS_PATH,
        EVALUATION_LABELS_PATH,
        EVALUATION_MANIFEST_PATH,
        latency_path,
    ]:

        print(path)


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    # Protect existing human annotations.

    if EVALUATION_LABELS_PATH.exists():

        raise FileExistsError(
            "Annotation file already exists. "
            "Back it up before rebuilding the pool."
        )

    queries = load_queries()

    print(
        f"\nLoaded {len(queries)} evaluation questions"
    )

    builder = FinancialCandidatePool()

    pool, rankings, latencies, elapsed = (
        builder.build(queries)
    )

    validate_pool(
        pool,
        rankings,
        queries,
    )

    save_artifacts(
        pool,
        rankings,
        latencies,
        elapsed,
    )


if __name__ == "__main__":

    main()
