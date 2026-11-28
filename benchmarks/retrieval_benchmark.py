
import json
import time

import numpy as np

from config.settings import VECTORSTORE_DIR

from rag.retriever import (
    FinancialRetriever,
    RetrievalFilters
)


BENCHMARK_QUERIES = [

    (
        "NVDA",
        "Artificial intelligence GPU demand"
    ),

    (
        "AAPL",
        "iPhone sales and revenue growth"
    ),

    (
        "MSFT",
        "Cloud computing and Azure revenue"
    ),

    (
        "GOOGL",
        "Digital advertising and AI investments"
    ),

    (
        "AMD",
        "Semiconductor competition and supply chain"
    ),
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

        "max_ms": round(
            float(np.max(values)), 3
        ),
    }


def run_benchmark(repetitions=10):

    retriever = FinancialRetriever()

    # Warm up the embedding model.

    retriever.retrieve(
        "Financial performance",
        top_k=5
    )

    total_latencies = []

    embedding_latencies = []

    search_latencies = []

    candidate_counts = []

    filter_violations = 0

    empty_results = 0

    start = time.perf_counter()

    for _ in range(repetitions):

        for ticker, query in BENCHMARK_QUERIES:

            response = retriever.retrieve(

                query=query,

                filters=RetrievalFilters(
                    tickers=[ticker]
                ),

                top_k=5
            )

            total_latencies.append(
                response.total_latency_ms
            )

            embedding_latencies.append(
                response.embedding_latency_ms
            )

            search_latencies.append(
                response.search_latency_ms
            )

            candidate_counts.append(
                response.total_candidates
            )

            if not response.results:

                empty_results += 1

            for result in response.results:

                if result.ticker != ticker:

                    filter_violations += 1

    elapsed = time.perf_counter() - start

    report = {

        "total_requests": len(total_latencies),

        "total_seconds": round(elapsed, 3),

        "requests_per_second": round(
            len(total_latencies) / elapsed,
            3
        ),

        "end_to_end_retrieval": summarize(
            total_latencies
        ),

        "query_embedding": summarize(
            embedding_latencies
        ),

        "vector_search_and_ranking": summarize(
            search_latencies
        ),

        "average_candidates": round(
            float(np.mean(candidate_counts)),
            2
        ),

        "filter_violations": filter_violations,

        "empty_results": empty_results,
    }

    output_path = (
        VECTORSTORE_DIR
        / "retrieval_benchmark.json"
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

    print("\nFINRESEARCH AI RETRIEVAL BENCHMARK")

    print("=" * 65)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    assert filter_violations == 0

    assert empty_results == 0


if __name__ == "__main__":

    run_benchmark()
