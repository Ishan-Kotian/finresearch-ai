
import json
import time

import numpy as np

from config.settings import VECTORSTORE_DIR

from rag.hybrid_retriever import (
    FinancialHybridRetriever
)

from rag.retriever import RetrievalFilters


QUERIES = [

    ("NVDA", "Artificial intelligence GPU demand"),

    ("AAPL", "iPhone sales and revenue growth"),

    ("MSFT", "Cloud computing and Azure revenue"),

    ("GOOGL", "Digital advertising and AI investments"),

    ("AMD", "Semiconductor competition and supply chain"),
]


def summarize(values):

    return {

        "mean_ms": round(
            float(np.mean(values)), 3
        ),

        "p50_ms": round(
            float(np.percentile(values, 50)), 3
        ),

        "p95_ms": round(
            float(np.percentile(values, 95)), 3
        ),

        "p99_ms": round(
            float(np.percentile(values, 99)), 3
        ),
    }


def run_benchmark(repetitions=10):

    retriever = FinancialHybridRetriever()

    # Warm-up request.

    retriever.retrieve(
        "Financial performance",
        top_k=5
    )

    total = []

    dense = []

    sparse = []

    fusion = []

    candidate_counts = []

    violations = 0

    empty_results = 0

    start = time.perf_counter()

    for _ in range(repetitions):

        for ticker, query in QUERIES:

            response = retriever.retrieve(

                query=query,

                filters=RetrievalFilters(
                    tickers=[ticker]
                ),

                top_k=5
            )

            total.append(
                response.total_latency_ms
            )

            dense.append(
                response.dense_latency_ms
            )

            sparse.append(
                response.sparse_latency_ms
            )

            fusion.append(
                response.fusion_latency_ms
            )

            candidate_counts.append(
                response.fused_candidates
            )

            if not response.results:

                empty_results += 1

            violations += sum(

                result.ticker != ticker

                for result in response.results
            )

    elapsed = time.perf_counter() - start

    report = {

        "total_requests": len(total),

        "requests_per_second": round(
            len(total) / elapsed,
            3
        ),

        "hybrid_latency": summarize(total),

        "dense_latency": summarize(dense),

        "sparse_latency": summarize(sparse),

        "fusion_latency": summarize(fusion),

        "average_fused_candidates": round(
            float(np.mean(candidate_counts)),
            2
        ),

        "filter_violations": violations,

        "empty_results": empty_results,

        "bm25_index": (
            retriever.sparse.get_index_info()
        ),
    }

    output_path = (
        VECTORSTORE_DIR
        / "hybrid_benchmark.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2
        )

    print("\nHYBRID RETRIEVAL BENCHMARK")

    print("=" * 65)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    assert violations == 0

    assert empty_results == 0


if __name__ == "__main__":

    run_benchmark()
