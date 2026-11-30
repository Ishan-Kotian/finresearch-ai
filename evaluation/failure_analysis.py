import sqlite3
import json

from collections import Counter

import pandas as pd

from evaluation.batch_judge import (
    OUTPUT_DIR,
    load_candidate_pool,
    write_json,
)


RUN_DIR = OUTPUT_DIR / "development_v2"

DATABASE_PATH = (
    RUN_DIR / "checkpoint.sqlite3"
)


def main():

    if not DATABASE_PATH.is_file():

        raise FileNotFoundError(
            DATABASE_PATH
        )

    with sqlite3.connect(
        f"{DATABASE_PATH.resolve().as_uri()}?mode=ro",
        uri=True,
    ) as connection:

        failures = pd.read_sql_query(
            """
            SELECT
                query_id,
                chunk_id,
                error_type,
                error_message,
                created_at
            FROM failures
            ORDER BY id
            """,
            connection,
        )

        completed = pd.read_sql_query(
            """
            SELECT query_id, chunk_id
            FROM judgments
            """,
            connection,
        )

    pool = load_candidate_pool()

    development = pool[
        pool["split"] == "development"
    ].copy()

    keys = [
        "query_id",
        "chunk_id",
    ]

    completed_keys = set(
        completed[keys].itertuples(
            index=False,
            name=None,
        )
    )

    failed_keys = set(
        failures[keys].itertuples(
            index=False,
            name=None,
        )
    )

    unresolved_keys = (
        failed_keys - completed_keys
    )

    development_keys = set(
        development[keys].itertuples(
            index=False,
            name=None,
        )
    )

    if not (
        failed_keys | completed_keys
    ).issubset(development_keys):

        raise ValueError(
            "Checkpoint contains unexpected records"
        )

    unattempted_keys = (
        development_keys
        - failed_keys
        - completed_keys
    )

    attempts = (
        failures.groupby(keys)
        .size()
        .to_dict()
    )

    lookup = {
        (row["query_id"], row["chunk_id"]): row
        for row in development.to_dict(
            orient="records"
        )
    }

    unresolved = []

    for key in sorted(unresolved_keys):

        record = lookup[key]

        events = failures[
            (failures["query_id"] == key[0])
            & (failures["chunk_id"] == key[1])
        ]

        latest = events.iloc[-1]

        unresolved.append({
            "query_id": key[0],
            "chunk_id": key[1],
            "ticker": record["ticker"],
            "query": record["query"],
            "form": record["form"],
            "filing_date": str(
                record["filing_date"]
            ),
            "section_name": record["section_name"],
            "failure_attempts": int(
                attempts[key]
            ),
            "latest_error": latest[
                "error_message"
            ],
            "text": record["text"],
            "source_url": record["source_url"],
        })

    summary = {
        "total_development_records": len(
            development_keys
        ),
        "completed": len(completed_keys),
        "historical_failure_events": len(
            failures
        ),
        "unique_failed_records": len(
            failed_keys
        ),
        "unresolved_failed_records": len(
            unresolved_keys
        ),
        "previously_failed_now_completed": len(
            failed_keys & completed_keys
        ),
        "unattempted_records": len(
            unattempted_keys
        ),
        "error_distribution": dict(
            Counter(
                failures["error_message"]
            )
        ),
    }

    print("=" * 60)
    print("FINRESEARCH AI — FAILURE ANALYSIS")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    for record in unresolved:

        print("\n" + "-" * 60)

        print(
            "Query:", record["query_id"]
        )

        print(
            "Chunk:", record["chunk_id"]
        )

        print(
            "Attempts:", record["failure_attempts"]
        )

        print(
            "Error:", record["latest_error"]
        )

        print(
            "Question:", record["query"]
        )

        print(
            "Passage:", record["text"]
        )

    write_json(
        RUN_DIR / "failure_analysis.json",
        {
            "summary": summary,
            "unresolved_records": unresolved,
        },
    )

    pd.DataFrame(unresolved).to_csv(
        RUN_DIR / "unresolved_records.csv",
        index=False,
    )

    print("\nDiagnostic artifacts saved.")


if __name__ == "__main__":

    main()
