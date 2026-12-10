import argparse
import json

from collections import Counter

from news.corporate.client import CorporateHTTPClient
from news.corporate.parser import parse_entries

from news.corporate.schemas import (
    CorporateNewsArticle,
    validate_source_url,
)

from news.corporate.settings import (
    COMPANY_SOURCES,
    CORPORATE_NEWS_PATH,
    FEED_REGISTRY_PATH,
    INGESTION_REPORT_PATH,
    LIMITATIONS,
)

from news.documents.pipeline import atomic_write


def load_records(path=CORPORATE_NEWS_PATH):

    records = {}

    if not path.exists():
        return records

    with path.open(encoding="utf-8") as handle:

        for line in handle:

            if not line.strip():
                continue

            record = (
                CorporateNewsArticle.model_validate_json(line)
            )

            if record.article_id in records:
                raise ValueError("Duplicate stored article")

            records[record.article_id] = record

    return records


def merge_records(existing, incoming):

    merged = dict(existing)

    conflicts = []

    for record in incoming:

        previous = merged.get(record.article_id)

        if previous is None:

            merged[record.article_id] = record

            continue

        if (
            previous.content_hash != record.content_hash
            or previous.published_at != record.published_at
        ):

            conflicts.append({
                "article_id": record.article_id,
                "source_url": record.source_url,
                "reason": "Publisher metadata changed",
            })

            continue

        if record.ingested_at < previous.ingested_at:
            merged[record.article_id] = record

    return merged, conflicts


def save_records(records, path=CORPORATE_NEWS_PATH):

    ordered = sorted(
        records.values(),
        key=lambda item: (
            item.published_at,
            item.article_id,
        ),
    )

    content = "".join(
        record.model_dump_json() + "\n"
        for record in ordered
    )

    atomic_write(
        path,
        content.encode("utf-8"),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        choices=list(COMPANY_SOURCES),
        default=list(COMPANY_SOURCES),
    )

    args = parser.parse_args()

    if not FEED_REGISTRY_PATH.exists():
        raise SystemExit("Run feed discovery first")

    registry = json.loads(
        FEED_REGISTRY_PATH.read_text(
            encoding="utf-8"
        )
    )

    existing = load_records()

    merged = dict(existing)

    errors = []
    conflicts = []
    rejected = []

    retrieved = 0

    successful_feeds = 0

    covered_tickers = set()

    client = CorporateHTTPClient()

    for feed in registry["verified_feeds"]:

        ticker = feed["ticker"]

        if ticker not in args.tickers:
            continue

        try:

            url = validate_source_url(
                feed["feed_url"],
                ticker,
            )

            content, final_url = client.fetch(
                ticker, url
            )

            records, rejected_entries = parse_entries(
                ticker,
                final_url,
                content,
            )

            retrieved += len(records)

            merged, new_conflicts = merge_records(
                merged,
                records,
            )

            conflicts.extend(new_conflicts)

            rejected.extend([
                {
                    "ticker": ticker,
                    "feed_url": final_url,
                    **entry,
                }
                for entry in rejected_entries
            ])

            successful_feeds += 1

            if records:
                covered_tickers.add(ticker)

            print(
                f"{ticker}: "
                f"{len(records)} accepted, "
                f"{len(rejected_entries)} rejected",
                flush=True,
            )

            save_records(merged)

        except Exception as error:

            errors.append({
                "ticker": ticker,
                "feed_url": feed["feed_url"],
                "error": str(error),
            })

    missing = sorted(
        set(args.tickers) - covered_tickers
    )

    report = {
        "status": (
            "unavailable" if not retrieved
            else "partial" if (
                errors or conflicts or rejected or missing
            )
            else "success"
        ),
        "successful_feeds": successful_feeds,
        "existing_records": len(existing),
        "retrieved_records": retrieved,
        "stored_records": len(merged),
        "new_unique_records": len(merged) - len(existing),
        "records_by_company": dict(Counter(
            record.ticker
            for record in merged.values()
        )),
        "missing_tickers_this_run": missing,
        "rejected_entries": len(rejected),
        "rejected_details": rejected,
        "conflicts": conflicts,
        "errors": errors,
        "limitations": LIMITATIONS,
    }

    atomic_write(
        INGESTION_REPORT_PATH,
        json.dumps(report, indent=2).encode("utf-8"),
    )

    print(json.dumps(report, indent=2))

    if not retrieved:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
