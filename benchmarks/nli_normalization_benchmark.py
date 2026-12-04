import json
import time

from pathlib import Path
from collections import Counter

from verification.nli_engine import FinancialNLIEngine
from verification.financial_nli_adapter import FinancialNLIAdapter
from verification.financial_normalizer import normalize_financial_text


INPUT_PATH = Path(
    "data/evaluation/reports/"
    "verification_diagnostics_baseline.json"
)

OUTPUT_PATH = Path(
    "data/evaluation/reports/"
    "nli_normalization_benchmark.json"
)


def main():

    report = json.loads(
        INPUT_PATH.read_text()
    )

    engine = FinancialNLIEngine(
        device="cpu"
    )

    adapter = FinancialNLIAdapter(engine)

    pairs = []

    metadata = []

    for record in report["records"]:

        for eid, source in record["evidence"].items():

            pairs.append((
                source["text"],
                record["claim"],
            ))

            metadata.append({
                "question": record["question"],
                "evidence_id": eid,
                "ticker": source["ticker"],
            })

    if not pairs:

        raise ValueError(
            "No claim-evidence pairs available"
        )

    engine.predict([pairs[0]])

    started = time.perf_counter()

    raw_predictions = engine.predict(pairs)

    raw_latency = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()

    normalized_predictions = adapter.predict(pairs)

    normalized_latency = (
        time.perf_counter() - started
    ) * 1000

    records = []

    counts = Counter()

    for pair, meta, raw, normalized in zip(
        pairs,
        metadata,
        raw_predictions,
        normalized_predictions,
        strict=True,
    ):

        evidence, claim = pair

        delta = (
            normalized.entailment
            - raw.entailment
        )

        counts["total_pairs"] += 1

        counts[
            f"raw_{raw.label.value}"
        ] += 1

        counts[
            f"normalized_{normalized.label.value}"
        ] += 1

        if raw.entailment >= 0.8:
            counts["raw_high_entailment"] += 1

        if normalized.entailment >= 0.8:
            counts["normalized_high_entailment"] += 1

        if delta > 0.1:
            counts["normalization_improved"] += 1

        elif delta < -0.1:
            counts["normalization_degraded"] += 1

        else:
            counts["normalization_similar"] += 1

        records.append({
            **meta,
            "claim": claim,
            "evidence": evidence,
            "normalized_claim":
                normalize_financial_text(claim),
            "normalized_evidence":
                normalize_financial_text(evidence),
            "raw": raw.model_dump(mode="json"),
            "normalized":
                normalized.model_dump(mode="json"),
            "entailment_delta": delta,
        })

        print(
            meta["ticker"],
            "| raw:", round(raw.entailment, 4),
            "| normalized:",
            round(normalized.entailment, 4),
            "| delta:", round(delta, 4),
        )

    output = {
        "summary": dict(counts),
        "raw_latency_ms": raw_latency,
        "normalized_latency_ms": normalized_latency,
        "records": records,
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2)
    )

    print("\nNORMALIZATION BENCHMARK")

    print(json.dumps(dict(counts), indent=2))

    print("\nRAW LATENCY:", raw_latency)

    print("NORMALIZED LATENCY:", normalized_latency)

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
