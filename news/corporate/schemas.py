import hashlib
import json

from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from news.corporate.settings import COMPANY_SOURCES


def stable_hash(value):

    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def validate_source_url(url, ticker):

    if ticker not in COMPANY_SOURCES:
        raise ValueError("Unsupported ticker")

    parsed = urlsplit(url)

    if (
        parsed.scheme != "https"
        or parsed.netloc not in
        COMPANY_SOURCES[ticker]["hosts"]
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Unapproved source URL")

    if any(ord(char) < 32 for char in url):
        raise ValueError("Invalid URL characters")

    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        parsed.path or "/",
        parsed.query,
        "",
    ))


def make_article_id(ticker, source_url):

    return stable_hash({
        "ticker": ticker,
        "source_url": source_url,
    })


def make_content_hash(title):

    return stable_hash({
        "title": " ".join(title.split()),
    })


class CorporateNewsArticle(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    article_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    ticker: str

    publisher: str

    source_type: str = "corporate_rss"

    feed_url: str

    source_url: str

    title: str = Field(
        min_length=3,
        max_length=2000,
    )

    published_at: datetime

    ingested_at: datetime

    timestamp_precision: str = "exact"

    content_hash: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    content_rights: str = "unknown"

    entity_link_method: str = "publisher_association"

    @field_validator("published_at", "ingested_at")
    @classmethod
    def validate_timestamp(cls, value):

        if value.tzinfo is None:
            raise ValueError("Timezone required")

        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_article(self):

        if self.ticker not in COMPANY_SOURCES:
            raise ValueError("Unsupported ticker")

        if self.publisher != (
            COMPANY_SOURCES[self.ticker]["name"]
        ):
            raise ValueError("Publisher mismatch")

        for url in (self.feed_url, self.source_url):

            if validate_source_url(url, self.ticker) != url:
                raise ValueError("Noncanonical URL")

        if self.published_at > self.ingested_at:
            raise ValueError("Future publication")

        if self.article_id != make_article_id(
            self.ticker,
            self.source_url,
        ):
            raise ValueError("Article identity mismatch")

        if self.content_hash != make_content_hash(
            self.title
        ):
            raise ValueError("Content hash mismatch")

        if self.source_type != "corporate_rss":
            raise ValueError("Invalid source type")

        if self.timestamp_precision != "exact":
            raise ValueError("Unsupported timestamp precision")

        if self.content_rights != "unknown":
            raise ValueError("Rights not established")

        if self.entity_link_method != "publisher_association":
            raise ValueError("Invalid entity association")

        return self
