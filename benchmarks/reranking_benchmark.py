import json
import time

import numpy as np

from config.settings import VECTORSTORE_DIR
from rag.research_retriever import FinancialResearchRetriever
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
        "mean_ms": round(float(np.mean(values)), 3),
        "p50_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "p99_ms": round(float(np.percentile(values, 99)), 3),
        "max_ms": round(float(np.max(values)), 3),
    }


def run_benchmark(repetitions=3):

    if repetitions <= 0:
        raise ValueError("Repetitions must be positive")

    retriever = FinancialResearchRetriever()

    print("\nWarming up retrieval models...")

    retriever.retrieve(
        query="Financial performance",
        candidate_k=20,
        top_k=5,
    )

    total = []
    hybrid = []
    reranking = []
    candidate_counts = []

    changed_top_results = 0
    filter_violations = 0
    empty_results = 0
    truncated_candidates = 0

    start = time.perf_counter()

    for repetition in range(repetitions):

        for ticker, query in QUERIES:

            print(
                f"\nRound {repetition + 1}/{repetitions}"
                f" | {ticker} | {query}"
            )

            response = retriever.retrieve(
                query=query,
                filters=RetrievalFilters(
                    tickers=[ticker]
                ),
                candidate_k=20,
                top_k=5,
            )

            total.append(response.total_latency_ms)
            hybrid.append(response.hybrid_latency_ms)
            reranking.append(response.reranking_latency_ms)

            candidate_counts.append(
                response.reranked_candidates
            )

            truncated_candidates += (
                response.truncated_candidates
            )

            if not response.results:
                empty_results += 1

            elif response.results[0].original_rank != 1:
                changed_top_results += 1

            filter_violations += sum(
                item.ticker != ticker
                for item in response.results
            )

            print(
                f"Total latency: {response.total_latency_ms} ms"
                f" | Results: {response.total_results}"
            )

            print(
                f"Reranking latency: "
                f"{response.reranking_latency_ms} ms"
            )

            if response.results:
                result = response.results[0]

                print(
                    f"Original rank: {result.original_rank}"
                    f" | New rank: {result.rank}"
                    f" | Score: {result.reranker_score:.4f}"
                )

    elapsed = time.perf_counter() - start

    report = {
        "reranker_model": retriever.reranker.model_name,
        "device": retriever.reranker.device,
        "total_requests": len(total),
        "total_seconds": round(elapsed, 3),
        "requests_per_second": round(
            len(total) / elapsed, 3
        ),
        "end_to_end_latency": summarize(total),
        "hybrid_latency": summarize(hybrid),
        "reranking_latency": summarize(reranking),
        "average_reranked_candidates": round(
            float(np.mean(candidate_counts)), 2
        ),
        "changed_top_results": changed_top_results,
        "top_result_change_rate_pct": round(
            100 * changed_top_results / len(total), 2
        ),
        "truncated_candidates": truncated_candidates,
        "filter_violations": filter_violations,
        "empty_results": empty_results,
    }

    VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        VECTORSTORE_DIR / "reranking_benchmark.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nRERANKING BENCHMARK")
    print("=" * 65)
    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {output_path}")

    assert filter_violations == 0
    assert empty_results == 0


if __name__ == "__main__":
    run_benchmark()