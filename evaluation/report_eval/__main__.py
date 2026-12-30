"""Score finished reports against answers taken from the filings.

    python -m evaluation.report_eval            run the questions and score
    python -m evaluation.report_eval claims     collect filing claims to judge
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.report_eval.questions import (
    AS_OF,
    BEHAVIORS,
    COMPANIES,
    FIGURES,
    FILING_TOPICS,
)
from evaluation.report_eval.scoring import (
    CLAIM_COLUMNS,
    CORRECT,
    MISSING,
    UNLABELED,
    WRONG,
    behaved,
    describe_share,
    read_csv,
    score_claims,
    score_figures,
    write_csv,
)


FOLDER = Path(__file__).resolve().parent
ANSWERS = FOLDER / "answers.csv"
CLAIMS = FOLDER / "claims.csv"
RESULTS = Path("data/evaluation/reports/report_eval.json")


def ask(supervisor, question, **fields):
    from agents.supervisor_schemas import SupervisorRequest

    return supervisor.research(
        SupervisorRequest(question=question, **{"as_of": AS_OF, **fields})
    )


def make_supervisor():
    from agents.graphs.supervisor import ResearchSupervisor

    return ResearchSupervisor()


def run(supervisor, answers_path=ANSWERS, claims_path=CLAIMS, output=RESULTS):
    print(f"Running {len(FIGURES) + len(BEHAVIORS)} questions", flush=True)
    responses = {
        item.id: ask(supervisor, item.question) for item in FIGURES
    }
    figures = score_figures(responses, read_csv(answers_path))
    behavior = [
        {
            "id": item.id,
            "question": item.question,
            "expected": item.expected,
            "passed": behaved(
                item,
                ask(
                    supervisor,
                    item.question,
                    tickers=list(item.tickers),
                    as_of=item.as_of,
                ),
            ),
        }
        for item in BEHAVIORS
    ]

    counts = {
        name: sum(row["outcome"] == name for row in figures)
        for name in (CORRECT, WRONG, MISSING, UNLABELED)
    }
    labeled = len(figures) - counts[UNLABELED]
    answered = counts[CORRECT] + counts[WRONG]
    yes, no, unjudged = (
        score_claims(read_csv(claims_path))
        if claims_path.exists()
        else (0, 0, 0)
    )

    print("\nFIGURES")
    print("Correct:", describe_share(counts[CORRECT], labeled))
    print(
        "Correct when a figure was given:",
        describe_share(counts[CORRECT], answered),
    )
    print(f"Wrong: {counts[WRONG]}. No figure given: {counts[MISSING]}.")
    if counts[UNLABELED]:
        print(f"Still to fill in: {counts[UNLABELED]} rows of {answers_path}")
    for row in figures:
        if row["outcome"] in {WRONG, MISSING}:
            actual = (
                "no figure"
                if row["actual"] is None
                else f"{row['actual']:,.2f}"
            )
            print(
                f"  {row['id']} {row['outcome']}: report {actual}, "
                f"your answer {row['expected']:,} ({row['unit']})"
            )

    print("\nQUESTIONS TO REFUSE OR LIMIT")
    print(f"Handled correctly: {sum(b['passed'] for b in behavior)} of "
          f"{len(behavior)}")
    for row in behavior:
        if not row["passed"]:
            print(f"  {row['id']} failed: {row['question']}")

    print("\nFILING CLAIMS")
    print("Supported by the cited passage:", describe_share(yes, yes + no))
    if unjudged:
        print(f"Still to judge: {unjudged} rows of {claims_path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "run_at": datetime.now(timezone.utc).isoformat(),
                "as_of": str(AS_OF),
                "figure_counts": counts,
                "figures": figures,
                "behavior": behavior,
                "claims": {"yes": yes, "no": no, "unjudged": unjudged},
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {output}")
    return counts


def collect_claims(supervisor, path=CLAIMS):
    from agents.schemas import AgentName

    if path.exists():
        raise SystemExit(
            f"{path} already exists. Move it first, "
            "so your judgments are not overwritten."
        )
    rows = []
    for ticker in COMPANIES:
        for topic in FILING_TOPICS:
            question = f"What risks related to {topic} does {ticker} disclose?"
            print(question, flush=True)
            response = ask(supervisor, question, mode="deep")
            sources = {item.evidence_id: item for item in response.evidence}
            for finding in response.findings:
                if finding.agent != AgentName.SEC_RESEARCH:
                    continue
                cited = [sources[key] for key in finding.evidence_ids]
                rows.append(
                    {
                        "id": f"C{len(rows) + 1:02d}",
                        "company": ticker,
                        "claim": finding.statement,
                        "passage": "\n\n".join(i.passage for i in cited),
                        "source": "; ".join(i.label for i in cited),
                        "source_url": " ".join(i.url or "" for i in cited),
                        "supported": "",
                    }
                )
    write_csv(path, CLAIM_COLUMNS, rows)
    print(f"\nSaved {len(rows)} claims to {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.report_eval",
        description="Score finished reports against answers from the filings.",
    )
    parser.add_argument(
        "action", nargs="?", choices=["score", "claims"], default="score"
    )
    args = parser.parse_args(argv)
    if args.action == "claims":
        if CLAIMS.exists():
            collect_claims(None)
        collect_claims(make_supervisor())
    else:
        run(make_supervisor())


if __name__ == "__main__":
    main()
