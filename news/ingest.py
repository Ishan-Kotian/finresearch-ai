import argparse
import json
import os
import tempfile

from collections import Counter

from datetime import date

from news.settings import (
    SUPPORTED_TICKERS,
    NEWS_RAW_PATH,
    MAX_ARTICLES_PER_COMPANY,
)

from news.schemas import NewsArticle

from news.sources.sec import SECNewsSource


def load_existing(path=NEWS_RAW_PATH):

    if not path.exists():

        return []

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

        for line in handle:

            if line.strip():

                records.append(
                    NewsArticle.model_validate_json(
                        line
                    )
                )

    return records


def merge_records(existing, incoming):

    merged = {}

    for article in [
        *existing,
        *incoming,
    ]:

        previous = merged.get(
            article.article_id
        )

        if previous is None:

            merged[article.article_id] = (
                article
            )

            continue

        previous_data = previous.model_dump(
            exclude={"ingested_at"}
        )

        incoming_data = article.model_dump(
            exclude={"ingested_at"}
        )

        if previous_data != incoming_data:

            raise ValueError(
                "Conflicting source record: "
                + article.article_id
            )

        # Preserve earliest known local ingestion.
        if (
            article.ingested_at
            < previous.ingested_at
        ):

            merged[article.article_id] = (
                article
            )

    return sorted(
        merged.values(),
        key=lambda item: (
            item.published_at,
            item.article_id,
        ),
    )


def save_records(records, path=NEWS_RAW_PATH):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as handle:

            temporary_path = handle.name

            for article in records:

                handle.write(
                    article.model_dump_json()
                    + "\n"
                )

            handle.flush()

            os.fsync(handle.fileno())

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if (
            temporary_path
            and os.path.exists(
                temporary_path
            )
        ):

            os.unlink(temporary_path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(SUPPORTED_TICKERS),
    )

    parser.add_argument(
        "--start-date",
        required=True,
        type=date.fromisoformat,
    )

    parser.add_argument(
        "--end-date",
        required=True,
        type=date.fromisoformat,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=MAX_ARTICLES_PER_COMPANY,
    )

    args = parser.parse_args()

    tickers = [
        ticker.upper()
        for ticker in args.tickers
    ]

    if (
        not set(tickers).issubset(
            SUPPORTED_TICKERS
        )
        or len(tickers) != len(set(tickers))
    ):

        parser.error(
            "Invalid company scope"
        )

    if args.start_date > args.end_date:

        parser.error(
            "Invalid date range"
        )

    if not 1 <= args.limit <= MAX_ARTICLES_PER_COMPANY:

        parser.error(
            "Invalid article limit"
        )

    source = SECNewsSource()

    existing = load_existing()

    incoming = []

    counts = {}

    errors = {}

    for ticker in tickers:

        try:

            articles = source.fetch(
                ticker=ticker,
                start_date=args.start_date,
                end_date=args.end_date,
                limit=args.limit,
            )

            incoming.extend(articles)

            counts[ticker] = len(articles)

            print(
                f"{ticker}: "
                f"{len(articles)} records"
            )

        except Exception as error:

            errors[ticker] = (
                type(error).__name__
            )

            print(
                f"{ticker}: "
                f"{type(error).__name__}"
            )

    if not incoming:

        raise SystemExit(
            "No new records retrieved. "
            "Existing data remains unchanged."
        )

    merged = merge_records(
        existing,
        incoming,
    )

    save_records(merged)

    report = {
        "status": (
            "partial"
            if errors or any(
                value == 0
                for value in counts.values()
            )
            else "success"
        ),
        "existing_records": len(existing),
        "retrieved_records": len(incoming),
        "stored_records": len(merged),
        "new_unique_records": (
            len(merged) - len(existing)
        ),
        "retrieved_by_company": counts,
        "stored_by_company": dict(
            Counter(
                ticker
                for article in merged
                for ticker in article.tickers
            )
        ),
        "errors": errors,
        "coverage": (
            "Recent SEC submissions only; "
            "not exhaustive historical coverage"
        ),
        "output": str(NEWS_RAW_PATH),
    }

    print(
        json.dumps(report, indent=2)
    )

    if report["status"] != "success":

        raise SystemExit(2)


if __name__ == "__main__":
    main()
