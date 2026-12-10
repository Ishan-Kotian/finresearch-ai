import calendar

from datetime import datetime, timezone

import feedparser

from bs4 import BeautifulSoup

from news.corporate.schemas import (
    CorporateNewsArticle,
    validate_source_url,
    make_article_id,
    make_content_hash,
)

from news.corporate.settings import (
    COMPANY_SOURCES,
    MAX_ENTRIES_PER_FEED,
)


def parse_feed(content):

    parsed = feedparser.parse(content)

    if not parsed.version.startswith(
        ("rss", "atom")
    ):
        raise ValueError("Unsupported feed format")

    if parsed.bozo:
        raise ValueError("Malformed feed")

    return parsed


def normalize_title(value):

    soup = BeautifulSoup(value, "lxml")

    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    return " ".join(
        soup.get_text(" ", strip=True).split()
    )


def parse_entries(
    ticker,
    feed_url,
    content,
    ingested_at=None,
):

    ingested_at = (
        ingested_at
        if ingested_at is not None
        else datetime.now(timezone.utc)
    )

    if ingested_at.tzinfo is None:
        raise ValueError("Timezone required")

    feed_url = validate_source_url(
        feed_url, ticker
    )

    feed = parse_feed(content)

    records = []
    rejected = []

    for index, entry in enumerate(
        feed.entries[:MAX_ENTRIES_PER_FEED]
    ):

        try:

            title = normalize_title(
                entry.get("title", "")
            )

            source_url = validate_source_url(
                entry.get("link", ""),
                ticker,
            )

            # Do not substitute an update timestamp
            # for the original publication timestamp.
            timestamp = entry.get("published_parsed")

            if timestamp is None:
                raise ValueError(
                    "Publication timestamp unavailable"
                )

            raw_timestamp = entry.get("published", "")

            if ":" not in raw_timestamp:
                raise ValueError(
                    "Publication time precision unavailable"
                )

            published_at = datetime.fromtimestamp(
                calendar.timegm(timestamp),
                tz=timezone.utc,
            )

            record = CorporateNewsArticle(
                article_id=make_article_id(
                    ticker, source_url
                ),
                ticker=ticker,
                publisher=COMPANY_SOURCES[ticker]["name"],
                feed_url=feed_url,
                source_url=source_url,
                title=title,
                published_at=published_at,
                ingested_at=ingested_at,
                content_hash=make_content_hash(title),
            )

            records.append(record)

        except Exception as error:

            rejected.append({
                "entry_index": index,
                "error": str(error),
            })

    return records, rejected
