import json

from collections import Counter
from datetime import datetime, timezone

from news.ingest import load_existing

from news.documents.pipeline import (
    load_documents,
    verify_cached_document,
    raw_path,
    atomic_write,
)

from news.documents.parser import extract_html_text

from news.documents.settings import DOCUMENT_AUDIT_PATH


def main():

    articles = {
        article.article_id: article
        for article in load_existing()
    }

    documents = load_documents()

    errors = []

    covered = set()
    primary_covered = set()
    company_counts = Counter()
    type_counts = Counter()

    now = datetime.now(timezone.utc)

    for document in documents.values():

        reference = document.reference

        try:

            article = articles.get(
                reference.article_id
            )

            if article is None:
                raise ValueError("Missing parent filing")

            if reference.ticker not in article.tickers:
                raise ValueError("Ticker mismatch")

            if reference.accession != article.source_record_id:
                raise ValueError("Accession mismatch")

            if reference.published_at != article.published_at:
                raise ValueError("Publication timestamp mismatch")

            if document.downloaded_at > now:
                raise ValueError("Future download timestamp")

            if reference.document_type in {"8-K", "8-K/A"}:

                if reference.source_url != article.source_url:
                    raise ValueError("Primary source mismatch")

                if reference.document_type != article.form:
                    raise ValueError("Primary form mismatch")

            verify_cached_document(document)

            extracted = extract_html_text(
                raw_path(document).read_bytes()
            )

            if extracted != document.text:
                raise ValueError("Extraction reproducibility failed")

            covered.add(reference.article_id)

            if reference.document_type in {"8-K", "8-K/A"}:
                primary_covered.add(reference.article_id)

            company_counts[reference.ticker] += 1

            type_counts[reference.document_type] += 1

        except Exception as error:

            errors.append({
                "document_id": document.document_id,
                "error": str(error),
            })

    earnings_articles = {
        article.article_id
        for article in articles.values()
        if "2.02" in article.sec_items
    }

    report = {
        "parent_filings": len(articles),
        "stored_documents": len(documents),
        "valid_documents": len(documents) - len(errors),
        "invalid_documents": len(errors),
        "covered_filings": len(covered),
        "covered_primary_filings": len(primary_covered),
        "filing_coverage_ratio": (
            len(covered) / len(articles)
            if articles else 0
        ),
        "primary_coverage_ratio": (
            len(primary_covered) / len(articles)
            if articles else 0
        ),
        "earnings_filings": len(earnings_articles),
        "covered_earnings_filings": len(
            earnings_articles & covered
        ),
        "documents_by_company": dict(company_counts),
        "documents_by_type": dict(type_counts),
        "total_characters": sum(
            document.character_count
            for document in documents.values()
        ),
        "total_words": sum(
            document.word_count
            for document in documents.values()
        ),
        "errors": errors,
        "passed": bool(documents) and not errors,
    }

    atomic_write(
        DOCUMENT_AUDIT_PATH,
        json.dumps(report, indent=2).encode("utf-8"),
    )

    print(json.dumps(report, indent=2))

    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
