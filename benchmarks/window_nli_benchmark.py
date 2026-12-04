import json
import time

from pathlib import Path
from collections import Counter

import numpy as np

from verification.nli_engine import FinancialNLIEngine

from verification.financial_nli_adapter import (
    FinancialNLIAdapter,
)

from verification.window_verifier import (
    FinancialWindowVerifier,
)


ROOT = Path("data/evaluation/reports")

INPUT = ROOT / "verification_diagnostics_baseline.json"

OUTPUT = ROOT / "window_nli_benchmark.json"


def main():

    baseline = json.loads(INPUT.read_text())

    engine = FinancialNLIEngine(device="cpu")

    adapter = FinancialNLIAdapter(engine)

    verifier = FinancialWindowVerifier(
        engine=adapter,
        entailment_threshold=0.8,
        contradiction_threshold=0.8,
    )

    records = []

    counts = Counter()

    latencies = []

    started = time.perf_counter()

    for index, record in enumerate(
        baseline["records"],
        start=1,
    ):

        claim = record["claim"]

        print(
            f"\nCLAIM {index}: {claim}",
            flush=True,
        )

        for eid, source in record["evidence"].items():

            result = verifier.verify(
                claim=claim,
                evidence_id=eid,
                evidence_text=source["text"],
            )

            full = result.full_passage_prediction

            best = result.best_window

            baseline_supported = (
                not full.truncated
                and full.entailment >= 0.8
            )

            window_supported = (
                result.status.value == "supported"
            )

            counts["total_pairs"] += 1

            counts["total_windows"] += result.total_windows

            counts["truncated_windows"] += (
                result.truncated_windows
            )

            counts[
                f"window_{result.status.value}"
            ] += 1

            counts["baseline_supported_pairs"] += int(
                baseline_supported
            )

            counts["window_supported_pairs"] += int(
                window_supported
            )

            counts["newly_supported_pairs"] += int(
                window_supported
                and not baseline_supported
            )

            counts["lost_supported_pairs"] += int(
                baseline_supported
                and not window_supported
            )

            latencies.append(result.latency_ms)

            records.append({
                "claim_index": index,
                "question": record["question"],
                "ticker": source["ticker"],
                "source_url": source["source_url"],
                "evidence_text": source["text"],
                "baseline_supported": baseline_supported,
                "window_supported": window_supported,
                "result": result.model_dump(mode="json"),
            })

            print(
                eid,
                "| full:",
                round(full.entailment, 4),
                "| best:",
                round(
                    best.prediction.entailment, 4
                ) if best else None,
                "| status:",
                result.status.value,
                "| windows:",
                result.total_windows,
                flush=True,
            )

    if not records:
        raise ValueError("No benchmark records")

    total = counts["total_pairs"]

    summary = {
        **dict(counts),
        "baseline_support_rate":
            counts["baseline_supported_pairs"] / total,
        "window_support_rate":
            counts["window_supported_pairs"] / total,
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "mean_windows_per_pair":
            counts["total_windows"] / total,
        "elapsed_seconds":
            time.perf_counter() - started,
    }

    OUTPUT.write_text(
        json.dumps({
            "summary": summary,
            "records": records,
        }, indent=2)
    )

    print("\nWINDOW NLI BENCHMARK")

    print(json.dumps(summary, indent=2))

    print("\nREPORT:", OUTPUT)


if __name__ == "__main__":

    main()
