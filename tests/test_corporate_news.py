from datetime import datetime, timezone

import pytest

from news.corporate.schemas import (
    CorporateNewsArticle,
    validate_source_url,
    make_article_id,
    make_content_hash,
)

from news.corporate.discovery import discover_feed_urls

from news.corporate.parser import (
    parse_feed,
    parse_entries,
    normalize_title,
)

from news.corporate.ingest import (
    merge_records,
    load_records,
    save_records,
)


UTC = timezone.utc

FEED_URL = (
    "https://www.apple.com/newsroom/rss-feed.rss"
)

ARTICLE_URL = (
    "https://www.apple.com/newsroom/example/"
)

INGESTED = datetime(
    2025, 6, 1, tzinfo=UTC
)


def rss(
    title="Example corporate announcement",
    link=ARTICLE_URL,
    published="Wed, 28 May 2025 20:30:00 GMT",
):

    date_element = (
        f"<pubDate>{published}</pubDate>"
        if published else ""
    )

    return f"""
    <?xml version="1.0"?>
    <rss version="2.0">
      <channel>
        <title>Test Feed</title>
        <link>https://www.apple.com/newsroom/</link>
        <description>Synthetic test feed</description>
        <item>
          <title>{title}</title>
          <link>{link}</link>
          {date_element}
        </item>
      </channel>
    </rss>
    """.strip().encode()


def parse(content):

    return parse_entries(
        "AAPL",
        FEED_URL,
        content,
        ingested_at=INGESTED,
    )


@pytest.fixture
def article():

    records, rejected = parse(rss())

    assert not rejected

    return records[0]


def test_valid_feed():

    assert parse_feed(rss()).version == "rss20"


def test_html_not_feed():

    with pytest.raises(ValueError):
        parse_feed(b"<html>Not a feed</html>")


def test_valid_article(article):

    assert article.ticker == "AAPL"

    assert article.publisher == "Apple"


def test_publication_timestamp(article):

    assert article.published_at == datetime(
        2025, 5, 28, 20, 30, tzinfo=UTC
    )


def test_article_identity(article):

    assert article.article_id == make_article_id(
        "AAPL", ARTICLE_URL
    )


def test_content_identity(article):

    assert article.content_hash == make_content_hash(
        article.title
    )


def test_json_roundtrip(article):

    assert CorporateNewsArticle.model_validate_json(
        article.model_dump_json()
    ) == article


def test_normalize_title():

    assert normalize_title(
        "<b>Corporate</b>   announcement"
    ) == "Corporate announcement"


@pytest.mark.parametrize(
    "url",
    [
        "http://www.apple.com/newsroom/",
        "https://evil.com/newsroom/",
        "https://www.apple.com@evil.com/newsroom/",
        "https://www.apple.com.evil.com/newsroom/",
        "https://www.apple.com:9999/newsroom/",
        "https://news.microsoft.com/",
    ],
)
def test_unsafe_urls(url):

    with pytest.raises(ValueError):
        validate_source_url(url, "AAPL")


def test_fragment_removed():

    assert validate_source_url(
        ARTICLE_URL + "#section",
        "AAPL",
    ) == ARTICLE_URL


def test_missing_timestamp():

    records, rejected = parse(
        rss(published=None)
    )

    assert not records

    assert len(rejected) == 1


def test_future_timestamp():

    records, rejected = parse(
        rss(
            published="Wed, 28 May 2030 20:30:00 GMT"
        )
    )

    assert not records

    assert len(rejected) == 1


def test_date_only_rejected():

    records, rejected = parse(
        rss(published="28 May 2025")
    )

    assert not records

    assert len(rejected) == 1


def test_external_article_rejected():

    records, rejected = parse(
        rss(link="https://evil.com/example")
    )

    assert not records

    assert len(rejected) == 1


def test_feed_discovery():

    content = b"""
    <html>
      <head>
        <link rel="alternate"
              type="application/rss+xml"
              href="/newsroom/rss-feed.rss">
      </head>
    </html>
    """

    assert discover_feed_urls(
        "AAPL",
        ARTICLE_URL,
        content,
    ) == [FEED_URL]


def test_external_feed_discovery():

    content = b"""
    <link rel="alternate"
          type="application/rss+xml"
          href="https://evil.com/rss">
    """

    assert discover_feed_urls(
        "AAPL",
        ARTICLE_URL,
        content,
    ) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"ticker": "INTC"},
        {"publisher": "Microsoft"},
        {"article_id": "a" * 64},
        {"content_hash": "b" * 64},
        {"content_rights": "licensed"},
        {"source_type": "sec"},
        {"timestamp_precision": "date_only"},
        {"entity_link_method": "verified"},
    ],
)
def test_invalid_article(article, changes):

    data = article.model_dump()

    data.update(changes)

    with pytest.raises(ValueError):
        CorporateNewsArticle.model_validate(data)


def test_duplicate_merge(article):

    merged, conflicts = merge_records(
        {},
        [article, article],
    )

    assert len(merged) == 1

    assert not conflicts


def test_changed_headline(article):

    data = article.model_dump()

    data["title"] = "Changed announcement"

    data["content_hash"] = make_content_hash(
        data["title"]
    )

    changed = CorporateNewsArticle.model_validate(data)

    merged, conflicts = merge_records(
        {article.article_id: article},
        [changed],
    )

    assert merged[article.article_id] == article

    assert len(conflicts) == 1


def test_storage_roundtrip(article, tmp_path):

    path = tmp_path / "corporate_news.jsonl"

    records = {
        article.article_id: article
    }

    save_records(records, path)

    assert load_records(path) == records


def test_empty_storage(tmp_path):

    assert load_records(
        tmp_path / "missing.jsonl"
    ) == {}


def test_duplicate_storage_rejected(article, tmp_path):

    path = tmp_path / "duplicate.jsonl"

    line = article.model_dump_json() + "\n"

    path.write_text(
        line + line,
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_records(path)
