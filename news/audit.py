import json

from collections import Counter
from datetime import datetime, timezone

from news.settings import (
    NEWS_RAW_PATH,
    NEWS_AUDIT_PATH,
    SUPPORTED_TICKERS,
)

from news.schemas import NewsArticle


def main():

    if not NEWS_RAW_PATH.exists():
        raise SystemExit("News dataset does not exist")

    records = []
    invalid = []

    with NEWS_RAW_PATH.open(encoding="utf-8") as handle:

        for line_number, line in enumerate(handle, 1):

            if not line.strip():
                continue

            try:
                records.append(
                    NewsArticle.model_validate_json(line)
                )

            except Exception as error:
                invalid.append({
                    "line": line_number,
                    "error": str(error),
                })

    identities = Counter(
        article.article_id
        for article in records
    )

    companies = Counter(
        ticker
        for article in records
        for ticker in article.tickers
    )

    forms = Counter(
        article.form
        for article in records
    )

    items = Counter(
        code
        for article in records
        for code in article.sec_items
    )

    precision = Counter(
        article.timestamp_precision.value
        for article in records
    )

    duplicates = sum(
        count - 1
        for count in identities.values()
        if count > 1
    )

    now = datetime.now(timezone.utc)

    future_records = sum(
        article.published_at > now
        or article.ingested_at > now
        for article in records
    )

    coverage = {}

    for ticker in SUPPORTED_TICKERS:

        selected = [
            article
            for article in records
            if ticker in article.tickers
        ]

        coverage[ticker] = {
            "records": len(selected),
            "first_publication": min(
                (
                    article.published_at.isoformat()
                    for article in selected
                ),
                default=None,
            ),
            "last_publication": max(
                (
                    article.published_at.isoformat()
                    for article in selected
                ),
                default=None,
            ),
        }

    missing = [
        ticker
        for ticker in SUPPORTED_TICKERS
        if not companies[ticker]
    ]

    report = {
        "total_records": len(records) + len(invalid),
        "valid_records": len(records),
        "invalid_records": len(invalid),
        "duplicate_article_ids": duplicates,
        "future_records": future_records,
        "records_by_company": dict(companies),
        "records_by_form": dict(forms),
        "records_by_sec_item": dict(items),
        "timestamp_precision": dict(precision),
        "company_coverage": coverage,
        "companies_without_records": missing,
        "records_without_sec_items": sum(
            not article.sec_items
            for article in records
        ),
        "invalid_details": invalid,
    }

    report["passed"] = bool(
        records
        and not invalid
        and not duplicates
        and not future_records
        and not missing
    )

    NEWS_AUDIT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    NEWS_AUDIT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if not report["passed"]:
        raise SystemExit("News audit failed")


if __name__ == "__main__":
    main()
