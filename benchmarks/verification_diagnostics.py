import argparse
import json
import time

from pathlib import Path
from collections import Counter

from research.schemas import ResearchRequest
from research.rag_engine import FinancialRAGEngine

from verification.nli_engine import FinancialNLIEngine
from verification.financial_nli_adapter import FinancialNLIAdapter
from verification.claim_verifier import FinancialClaimVerifier
from verification.window_verifier import FinancialWindowVerifier
from verification.numeric_verifier import FinancialNumericVerifier
from verification.combined_verifier import CombinedFinancialVerifier
from verification.strict_verifier import StrictFinancialVerifier
from verification.fact_alignment import FinancialFactAlignmentEngine


QUESTIONS = [
    "Explain NVIDIA data center revenue growth.",
    "Analyze Apple iPhone revenue.",
    "Explain Microsoft cloud revenue growth.",
    "Analyze Alphabet advertising revenue.",
    "Explain AMD data center performance.",
]

OUTPUT_PATH = Path(
    "data/evaluation/reports/verification_diagnostics.json"
)


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Show why each generated filing claim passed or failed."
    )
    parser.add_argument("questions", nargs="*", default=QUESTIONS)
    parser.add_argument(
        "--mode", choices=["fast", "deep"], default="fast"
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()

    nli = FinancialNLIEngine(device="cpu")

    semantic = FinancialClaimVerifier(
        FinancialNLIAdapter(nli)
    )

    # Not used for the verdict. Shown to compare whole-passage scores
    # with scores for three sentences at a time.
    windows = FinancialWindowVerifier(FinancialNLIAdapter(nli))

    numeric = FinancialNumericVerifier()

    combined = CombinedFinancialVerifier(
        semantic,
        numeric,
    )

    strict = StrictFinancialVerifier(combined)

    fact_engine = FinancialFactAlignmentEngine()

    records = []

    counts = Counter()

    with FinancialRAGEngine() as engine:

        for question in args.questions:

            print("\n" + "=" * 70)
            print("QUESTION:", question)

            response = engine.research(
                ResearchRequest(
                    question=question,
                    mode=args.mode,
                    top_k=5,
                )
            )

            print("GENERATION STATUS:", response.status)

            counts[f"generation_{response.status}"] += 1

            if not response.claims:
                continue

            registry = {
                source.evidence_id: source
                for source in response.sources
            }

            semantic_report = semantic.verify(
                response.claims,
                registry,
            )

            numeric_report = numeric.verify(
                response.claims,
                registry,
            )

            combined_report = combined.verify(
                response.claims,
                registry,
            )

            strict_report = strict.verify(
                response.claims,
                registry,
            )

            for index, claim in enumerate(response.claims):

                semantic_result = semantic_report.results[index]

                numeric_result = numeric_report.results[index]

                combined_result = combined_report.results[index]

                strict_result = strict_report.results[index]

                fact_result = fact_engine.verify_claim(
                    claim,
                    registry,
                )

                counts["total_claims"] += 1

                counts[
                    f"semantic_{semantic_result.status.value}"
                ] += 1

                counts[
                    f"numeric_{numeric_result.status.value}"
                ] += 1

                counts[
                    f"fact_{fact_result.status.value}"
                ] += 1

                counts[
                    f"combined_{combined_result.decision.value}"
                ] += 1

                counts[
                    f"strict_{strict_result.decision.value}"
                ] += 1

                print("\nCLAIM:", claim.claim)

                print(
                    "SEMANTIC:",
                    semantic_result.status.value,
                )

                print(
                    "NUMERIC:",
                    numeric_result.status.value,
                )

                print(
                    "FACT ALIGNMENT:",
                    fact_result.status.value,
                )

                print(
                    "COMBINED:",
                    combined_result.decision.value,
                )

                print(
                    "STRICT:",
                    strict_result.decision.value,
                )

                print(
                    "REASONS:",
                    strict_result.reasons,
                )

                for item in semantic_result.evidence_results:

                    prediction = item.prediction

                    print(
                        "NLI:",
                        item.evidence_id,
                        "entailment:",
                        round(prediction.entailment, 4),
                        "neutral:",
                        round(prediction.neutral, 4),
                        "contradiction:",
                        round(prediction.contradiction, 4),
                        "truncated:",
                        prediction.truncated,
                    )

                window_results = []

                for eid in dict.fromkeys(claim.evidence_ids):

                    window = windows.verify(
                        claim.claim, eid, registry[eid].text
                    )

                    window_results.append(window)

                    best = window.best_window

                    print(
                        "WINDOWS:",
                        eid,
                        window.status.value,
                        "best entailment:",
                        round(best.prediction.entailment, 4)
                        if best else None,
                    )

                counts["window_supported"] += any(
                    window.status.value == "supported"
                    for window in window_results
                )

                records.append({
                    "question": question,
                    "claim": claim.claim,
                    "semantic": semantic_result.model_dump(
                        mode="json"
                    ),
                    "numeric": numeric_result.model_dump(
                        mode="json"
                    ),
                    "fact_alignment": fact_result.model_dump(
                        mode="json"
                    ),
                    "combined": combined_result.model_dump(
                        mode="json"
                    ),
                    "strict": strict_result.model_dump(
                        mode="json"
                    ),
                    "windows": [
                        window.model_dump(mode="json")
                        for window in window_results
                    ],

                    "evidence": {
                        eid: registry[eid].model_dump(
                            mode="json"
                        )
                        for eid in claim.evidence_ids
                    },
                })

    report = {
        "summary": dict(counts),
        "elapsed_seconds": time.perf_counter() - started,
        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nDIAGNOSTIC SUMMARY")

    print(json.dumps(dict(counts), indent=2))

    print("\nREPORT:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
