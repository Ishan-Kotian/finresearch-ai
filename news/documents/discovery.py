import re

from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from news.documents.schemas import DocumentReference

from news.documents.settings import (
    MAX_EXHIBITS_PER_FILING,
    ALLOWED_EXTENSIONS,
)


def filing_index_url(article):

    directory = article.source_url.rsplit("/", 1)[0]

    return (
        directory
        + "/"
        + article.source_record_id
        + "-index.htm"
    )


def primary_reference(article):

    return DocumentReference(
        article_id=article.article_id,
        ticker=article.tickers[0],
        accession=article.source_record_id,
        document_type=article.form,
        filename=article.source_url.rsplit("/", 1)[-1],
        source_url=article.source_url,
        description="Primary SEC filing",
        published_at=article.published_at,
    )


def discover_exhibits(article, index_html):

    soup = BeautifulSoup(index_html, "lxml")

    table = soup.find(
        "table",
        attrs={"summary": "Document Format Files"},
    )

    if table is None:
        raise ValueError("SEC document table not found")

    directory = article.source_url.rsplit("/", 1)[0]

    references = {}

    for row in table.find_all("tr"):

        cells = row.find_all("td")

        if len(cells) < 4:
            continue

        document_type = cells[3].get_text(
            strip=True
        ).upper()

        if not re.fullmatch(
            r"EX-99(?:\.\d+)?",
            document_type,
        ):
            continue

        link = cells[2].find("a", href=True)

        if link is None:
            continue

        href = link["href"]

        parsed = urlsplit(href)

        if parsed.scheme or parsed.netloc:

            if (
                parsed.scheme != "https"
                or parsed.netloc != "www.sec.gov"
            ):
                continue

        if parsed.query or parsed.fragment:
            continue

        path = parsed.path

        filename = path.rsplit("/", 1)[-1]

        if not filename.lower().endswith(
            ALLOWED_EXTENSIONS
        ):
            continue

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+",
            filename,
        ):
            continue

        expected_url = directory + "/" + filename

        expected_path = urlsplit(expected_url).path

        if path not in {filename, expected_path}:
            continue

        reference = DocumentReference(
            article_id=article.article_id,
            ticker=article.tickers[0],
            accession=article.source_record_id,
            document_type=document_type,
            filename=filename,
            source_url=expected_url,
            description=cells[1].get_text(
                " ", strip=True
            )[:2000],
            published_at=article.published_at,
        )

        previous = references.get(
            reference.document_id
        )

        if previous and previous != reference:
            raise ValueError("Conflicting exhibit metadata")

        references[reference.document_id] = reference

    ordered = sorted(
        references.values(),
        key=lambda item: (
            item.document_type,
            item.filename,
        ),
    )

    return ordered[:MAX_EXHIBITS_PER_FILING]
