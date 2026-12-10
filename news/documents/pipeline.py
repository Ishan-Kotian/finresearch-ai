import argparse
import json
import os
import tempfile

from collections import Counter

from news.ingest import load_existing
from news.settings import SUPPORTED_TICKERS

from news.documents.client import SECDocumentClient

from news.documents.discovery import (
    filing_index_url,
    primary_reference,
    discover_exhibits,
)

from news.documents.parser import (
    parse_document,
    sha256_bytes,
)

from news.documents.schemas import ExtractedDocument

from news.documents.settings import (
    RAW_HTML_DIR,
    DOCUMENT_OUTPUT_PATH,
    DOCUMENT_REPORT_PATH,
)


def atomic_write(path, content):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            delete=False,
        ) as handle:

            temporary = handle.name

            handle.write(content)
            handle.flush()

            os.fsync(handle.fileno())

        os.replace(temporary, path)

    finally:

        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def load_documents(path=DOCUMENT_OUTPUT_PATH):

    documents = {}

    if not path.exists():
        return documents

    with path.open(encoding="utf-8") as handle:

        for line in handle:

            if not line.strip():
                continue

            document = (
                ExtractedDocument.model_validate_json(line)
            )

            if document.document_id in documents:
                raise ValueError("Duplicate stored document")

            documents[document.document_id] = document

    return documents


def save_documents(documents):

    records = sorted(
        documents.values(),
        key=lambda item: (
            item.reference.published_at,
            item.document_id,
        ),
    )

    payload = "".join(
        document.model_dump_json() + "\n"
        for document in records
    )

    atomic_write(
        DOCUMENT_OUTPUT_PATH,
        payload.encode("utf-8"),
    )


def raw_path(document):

    return RAW_HTML_DIR / (
        document.document_id
        + "_"
        + document.raw_sha256
        + ".html"
    )


def verify_cached_document(document):

    path = raw_path(document)

    if not path.exists():
        raise ValueError("Cached raw HTML missing")

    content = path.read_bytes()

    if len(content) != document.raw_bytes:
        raise ValueError("Cached byte count mismatch")

    if sha256_bytes(content) != document.raw_sha256:
        raise ValueError("Cached raw HTML hash mismatch")


def process_document(reference, client, documents):

    previous = documents.get(reference.document_id)

    if previous is not None:

        if previous.reference != reference:
            raise ValueError("Cached reference mismatch")

        verify_cached_document(previous)

        return "cached"

    content = client.fetch(reference.source_url)

    document = parse_document(
        reference,
        content,
    )

    atomic_write(
        raw_path(document),
        content,
    )

    documents[document.document_id] = document

    return "downloaded"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        default=list(SUPPORTED_TICKERS),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of parent filings",
    )

    parser.add_argument(
        "--earnings-only",
        action="store_true",
    )

    parser.add_argument(
        "--primary-only",
        action="store_true",
    )

    args = parser.parse_args()

    tickers = {
        ticker.upper()
        for ticker in args.tickers
    }

    if not tickers.issubset(SUPPORTED_TICKERS):
        parser.error("Unsupported company")

    if not 1 <= args.limit <= 500:
        parser.error("Limit must be between 1 and 500")

    articles = [
        article
        for article in load_existing()
        if article.source_type.value == "sec"
        and len(article.tickers) == 1
        and article.tickers[0] in tickers
        and (
            not args.earnings_only
            or "2.02" in article.sec_items
        )
    ]

    articles.sort(
        key=lambda item: (
            item.published_at,
            item.article_id,
        ),
        reverse=True,
    )

    articles = articles[:args.limit]

    if not articles:
        raise SystemExit("No matching SEC filings")

    documents = load_documents()

    client = SECDocumentClient()

    counters = Counter()

    errors = []

    for index, article in enumerate(
        articles, start=1
    ):

        print(
            f"[{index}/{len(articles)}] "
            f"{article.tickers[0]} "
            f"{article.source_record_id}",
            flush=True,
        )

        references = []

        try:

            references.append(
                primary_reference(article)
            )

        except Exception as error:

            errors.append({
                "article_id": article.article_id,
                "stage": "primary_reference",
                "error": str(error),
            })

        if not args.primary_only:

            try:

                index_html = client.fetch(
                    filing_index_url(article)
                )

                references.extend(
                    discover_exhibits(
                        article,
                        index_html,
                    )
                )

            except Exception as error:

                errors.append({
                    "article_id": article.article_id,
                    "stage": "exhibit_discovery",
                    "error": str(error),
                })

        counters["discovered"] += len(references)

        for reference in references:

            try:

                status = process_document(
                    reference,
                    client,
                    documents,
                )

                counters[status] += 1

                print(
                    f"  {reference.document_type}: "
                    f"{status}",
                    flush=True,
                )

            except Exception as error:

                counters["failed"] += 1

                errors.append({
                    "article_id": article.article_id,
                    "document_id": reference.document_id,
                    "stage": "document_processing",
                    "error": str(error),
                })

                print(
                    f"  Failed: {type(error).__name__}",
                    flush=True,
                )

        # Checkpoint after every parent filing.
        save_documents(documents)

    accepted = (
        counters["downloaded"]
        + counters["cached"]
    )

    status = (
        "failed" if not accepted
        else "partial" if errors
        else "success"
    )

    report = {
        "status": status,
        "requested_filings": len(articles),
        "discovered_documents": counters["discovered"],
        "downloaded_documents": counters["downloaded"],
        "cached_documents": counters["cached"],
        "failed_documents": counters["failed"],
        "stored_documents": len(documents),
        "stored_characters": sum(
            item.character_count
            for item in documents.values()
        ),
        "stored_words": sum(
            item.word_count
            for item in documents.values()
        ),
        "documents_by_company": dict(Counter(
            item.reference.ticker
            for item in documents.values()
        )),
        "documents_by_type": dict(Counter(
            item.reference.document_type
            for item in documents.values()
        )),
        "errors": errors,
    }

    atomic_write(
        DOCUMENT_REPORT_PATH,
        json.dumps(report, indent=2).encode("utf-8"),
    )

    print(json.dumps(report, indent=2))

    if status != "success":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
