from datetime import datetime, timezone

import pytest

from news.identity import (
    make_article_id,
    make_content_hash,
)

from news.schemas import NewsArticle

from news.documents.schemas import (
    DocumentReference,
    ExtractedDocument,
    validate_sec_url,
)

from news.documents.discovery import (
    primary_reference,
    filing_index_url,
    discover_exhibits,
)

from news.documents.parser import (
    extract_html_text,
    parse_document,
)

from news.documents.pipeline import atomic_write


@pytest.fixture
def article():

    accession = "0001045810-25-000001"
    title = "NVDA Form 8-K"

    return NewsArticle(
        article_id=make_article_id(
            "SEC EDGAR", accession
        ),
        source_record_id=accession,
        source_name="SEC EDGAR",
        source_type="sec",
        source_url=(
            "https://www.sec.gov/Archives/edgar/data/"
            "1045810/000104581025000001/event.htm"
        ),
        title=title,
        content_hash=make_content_hash(title),
        published_at=datetime(
            2025, 5, 28, 20, 30,
            tzinfo=timezone.utc,
        ),
        ingested_at=datetime(
            2025, 5, 29,
            tzinfo=timezone.utc,
        ),
        timestamp_precision="exact",
        tickers=("NVDA",),
        form="8-K",
        sec_items=("2.02", "9.01"),
    )


@pytest.fixture
def html():

    return b"""
    <html>
      <head><title>Example</title></head>
      <body>
        <script>REMOVE_SCRIPT</script>
        <style>REMOVE_STYLE</style>
        <div style="display:none">REMOVE_HIDDEN</div>
        <ix:hidden>REMOVE_XBRL</ix:hidden>
        <h1>Financial Results</h1>
        <p>The company reported quarterly financial
        results and discussed its business operations,
        financial performance and market conditions.</p>
        <table>
          <tr><td>Revenue</td><td>$100 million</td></tr>
          <tr><td>Gross margin</td><td>50%</td></tr>
        </table>
      </body>
    </html>
    """


def index_html(href="ex99.htm", kind="EX-99.1"):

    return f"""
    <table summary="Document Format Files">
      <tr>
        <td>1</td>
        <td>Press release</td>
        <td><a href="{href}">Document</a></td>
        <td>{kind}</td>
        <td>1234</td>
      </tr>
    </table>
    """.encode()


def test_primary_reference(article):

    reference = primary_reference(article)

    assert reference.ticker == "NVDA"
    assert reference.document_type == "8-K"


def test_stable_document_identity(article):

    assert (
        primary_reference(article).document_id
        == primary_reference(article).document_id
    )


def test_filing_index_url(article):

    assert filing_index_url(article).endswith(
        "0001045810-25-000001-index.htm"
    )


def test_exhibit_discovery(article):

    records = discover_exhibits(
        article,
        index_html(),
    )

    assert len(records) == 1
    assert records[0].document_type == "EX-99.1"


def test_exhibit_absolute_path(article):

    records = discover_exhibits(
        article,
        index_html(
            "/Archives/edgar/data/1045810/"
            "000104581025000001/ex99.htm"
        ),
    )

    assert len(records) == 1


@pytest.mark.parametrize(
    "href",
    [
        "https://example.com/ex99.htm",
        "../ex99.htm",
        "/other/ex99.htm",
        "ex99.pdf",
        "ex99.htm?redirect=1",
        "ex99.htm#fragment",
        "/Archives/edgar/data/320193/"
        "000104581025000001/ex99.htm",
    ],
)
def test_unsafe_exhibit_rejected(article, href):

    assert discover_exhibits(
        article,
        index_html(href),
    ) == []


def test_non_exhibit_ignored(article):

    assert discover_exhibits(
        article,
        index_html(kind="EX-10.1"),
    ) == []


def test_missing_document_table(article):

    with pytest.raises(ValueError):
        discover_exhibits(
            article,
            b"<html></html>",
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://www.sec.gov/test",
        "https://evil.com/test",
        "https://www.sec.gov@evil.com/test",
        "https://www.sec.gov/other/test",
        "https://www.sec.gov:1234/test",
    ],
)
def test_unsafe_url(url):

    with pytest.raises(ValueError):
        validate_sec_url(url)


def test_reference_scope_mismatch(article):

    data = primary_reference(article).model_dump()

    data["ticker"] = "AAPL"

    with pytest.raises(ValueError):
        DocumentReference.model_validate(data)


def test_extract_financial_text(html):

    text = extract_html_text(html)

    assert "Financial Results" in text
    assert "Revenue | $100 million" in text


@pytest.mark.parametrize(
    "marker",
    [
        "REMOVE_SCRIPT",
        "REMOVE_STYLE",
        "REMOVE_HIDDEN",
        "REMOVE_XBRL",
    ],
)
def test_remove_hidden_content(html, marker):

    assert marker not in extract_html_text(html)


def test_short_document_rejected():

    with pytest.raises(ValueError):
        extract_html_text(b"<p>Short</p>")


def test_document_hashes(article, html):

    document = parse_document(
        primary_reference(article),
        html,
    )

    assert len(document.raw_sha256) == 64
    assert len(document.text_sha256) == 64


def test_document_counts(article, html):

    document = parse_document(
        primary_reference(article),
        html,
    )

    assert document.character_count == len(document.text)
    assert document.word_count == len(document.text.split())


def test_document_roundtrip(article, html):

    document = parse_document(
        primary_reference(article),
        html,
    )

    restored = ExtractedDocument.model_validate_json(
        document.model_dump_json()
    )

    assert restored == document


@pytest.mark.parametrize(
    "changes",
    [
        {"text_sha256": "a" * 64},
        {"document_id": "b" * 64},
        {"character_count": 1},
        {"word_count": 1},
        {"content_rights": "licensed"},
        {
            "downloaded_at": datetime(
                2024, 1, 1,
                tzinfo=timezone.utc,
            )
        },
    ],
)
def test_invalid_document(article, html, changes):

    document = parse_document(
        primary_reference(article),
        html,
    )

    data = document.model_dump()
    data.update(changes)

    with pytest.raises(ValueError):
        ExtractedDocument.model_validate(data)


def test_atomic_write(tmp_path):

    path = tmp_path / "example.html"

    atomic_write(path, b"original")
    atomic_write(path, b"updated")

    assert path.read_bytes() == b"updated"
