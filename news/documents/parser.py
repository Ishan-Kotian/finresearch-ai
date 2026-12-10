import hashlib
import re

from datetime import datetime, timezone

from bs4 import BeautifulSoup

from news.documents.schemas import ExtractedDocument

from news.documents.settings import (
    MIN_DOCUMENT_TEXT_LENGTH,
    MAX_DOCUMENT_TEXT_LENGTH,
    DOCUMENT_VERSION,
)


def sha256_bytes(content):

    return hashlib.sha256(content).hexdigest()


def normalize_line(value):

    return re.sub(
        r"\s+", " ", value
    ).strip()


def extract_html_text(content):

    soup = BeautifulSoup(content, "lxml")

    for tag in soup.find_all([
        "script",
        "style",
        "noscript",
        "iframe",
        "svg",
        "head",
        "ix:hidden",
        "ix:header",
        "ix:references",
        "ix:resources",
    ]):
        tag.decompose()

    for tag in soup.select(
        '[hidden], [aria-hidden="true"]'
    ):
        tag.decompose()

    for tag in soup.find_all(style=True):

        style = tag.get("style", "").lower()

        if re.search(
            r"display\s*:\s*none|"
            r"visibility\s*:\s*hidden",
            style,
        ):
            tag.decompose()

    # Preserve financial table row relationships.
    for table in reversed(soup.find_all("table")):

        rows = []

        for row in table.find_all("tr"):

            cells = row.find_all(
                ["td", "th"],
                recursive=False,
            )

            values = [
                normalize_line(
                    cell.get_text(" ", strip=True)
                )
                for cell in cells
            ]

            if any(values):
                rows.append(" | ".join(values))

        if rows:

            replacement = soup.new_tag("pre")

            replacement.string = "\n".join(rows)

            table.replace_with(replacement)

    body = soup.body or soup

    for tag in body.find_all([
        "p", "div", "br", "li",
        "h1", "h2", "h3", "h4", "pre",
    ]):

        tag.insert_before("\n")
        tag.insert_after("\n")

    raw_text = body.get_text(
        separator=" ",
        strip=False,
    )

    lines = [
        normalize_line(line)
        for line in raw_text.splitlines()
    ]

    text = "\n".join(
        line for line in lines if line
    )

    if len(text) < MIN_DOCUMENT_TEXT_LENGTH:
        raise ValueError("Insufficient document text")

    if len(text) > MAX_DOCUMENT_TEXT_LENGTH:
        raise ValueError("Document text exceeds limit")

    lower = text.lower()

    if (
        "your request originates from an undeclared"
        in lower
        or "request rate threshold exceeded" in lower
    ):
        raise ValueError("SEC access restriction page")

    return text


def parse_document(
    reference,
    content,
    downloaded_at=None,
):

    text = extract_html_text(content)

    downloaded_at = (
        downloaded_at
        if downloaded_at is not None
        else datetime.now(timezone.utc)
    )

    return ExtractedDocument(
        document_id=reference.document_id,
        reference=reference,
        downloaded_at=downloaded_at,
        raw_sha256=sha256_bytes(content),
        text_sha256=sha256_bytes(
            text.encode("utf-8")
        ),
        raw_bytes=len(content),
        text=text,
        character_count=len(text),
        word_count=len(text.split()),
        parser_version=DOCUMENT_VERSION,
    )
