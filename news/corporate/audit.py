import json

from collections import Counter
from datetime import datetime, timezone

from news.corporate.ingest import load_records

from news.corporate.settings import (
    AUDIT_PATH,
    COMPANY_SOURCES,
)

from news.documents.pipeline import atomic_write


def main():

    records = list(load_records().values())

    now = datetime.now(timezone.utc)

    companies = Counter(
        record.ticker for record in records
    )

    future_records = sum(
        record.published_at > now
        or record.ingested_at > now
        for record in records
    )

    identities = {
        record.article_id
        for record in records
    }

    report = {
        "total_records": len(records),
        "unique_article_ids": len(identities),
        "duplicate_ids": len(records) - len(identities),
        "future_records": future_records,
        "records_by_company": dict(companies),
        "companies_covered": len(companies),
        "missing_companies": sorted(
            set(COMPANY_SOURCES) - set(companies)
        ),
        "first_publication": min(
            (
                record.published_at.isoformat()
                for record in records
            ),
            default=None,
        ),
        "last_publication": max(
            (
                record.published_at.isoformat()
                for record in records
            ),
            default=None,
        ),
        "unknown_content_rights": sum(
            record.content_rights == "unknown"
            for record in records
        ),
    }

    report["passed"] = bool(
        records
        and not report["duplicate_ids"]
        and not future_records
    )

    atomic_write(
        AUDIT_PATH,
        json.dumps(report, indent=2).encode("utf-8"),
    )

    print(json.dumps(report, indent=2))

    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
