from datetime import datetime
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from news.settings import (
    SUPPORTED_TICKERS,
    MAX_TITLE_LENGTH,
    MAX_SUMMARY_LENGTH,
    MAX_RESEARCH_ARTICLES,
)

from news.taxonomy import (
    NewsSourceType,
    ContentRights,
    TimestampPrecision,
    AvailabilityPolicy,
    NewsEventType,
)

from news.identity import (
    make_article_id,
    make_content_hash,
)

from news.temporal import normalize_utc


class NewsBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )


def normalize_ticker(value):

    value = value.strip().upper()

    if value not in SUPPORTED_TICKERS:

        raise ValueError(
            "Unsupported company"
        )

    return value


class NewsArticle(NewsBaseModel):

    article_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    source_record_id: str = Field(
        min_length=1,
        max_length=1000,
    )

    source_name: str = Field(
        min_length=1,
        max_length=200,
    )

    source_type: NewsSourceType

    source_url: str = Field(
        min_length=1,
        max_length=4000,
    )

    title: str = Field(
        min_length=1,
        max_length=MAX_TITLE_LENGTH,
    )

    summary: str | None = Field(
        default=None,
        max_length=MAX_SUMMARY_LENGTH,
    )

    published_at: datetime

    ingested_at: datetime

    timestamp_precision: TimestampPrecision

    tickers: tuple[str, ...] = Field(
        min_length=1,
        max_length=5,
    )

    content_hash: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    content_rights: ContentRights = (
        ContentRights.METADATA_ONLY
    )

    form: str | None = None

    sec_items: tuple[str, ...] = ()

    metadata: dict[str, str] = Field(
        default_factory=dict
    )

    @field_validator("published_at", "ingested_at")
    @classmethod
    def validate_timestamps(cls, value):

        return normalize_utc(value)

    @field_validator("title", "source_name")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:

            raise ValueError(
                "Empty text"
            )

        return value

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, values):

        values = tuple(
            normalize_ticker(value)
            for value in values
        )

        if len(values) != len(set(values)):

            raise ValueError(
                "Duplicate companies"
            )

        return values

    @field_validator("source_url")
    @classmethod
    def validate_url(cls, value):

        parsed = urlsplit(value)

        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):

            raise ValueError(
                "Invalid source URL"
            )

        return value

    @model_validator(mode="after")
    def validate_article(self):

        if self.published_at > self.ingested_at:

            raise ValueError(
                "Publication occurs after ingestion"
            )

        expected_id = make_article_id(
            self.source_name,
            self.source_record_id,
        )

        if self.article_id != expected_id:

            raise ValueError(
                "Article identity mismatch"
            )

        expected_hash = make_content_hash(
            self.title,
            self.summary,
        )

        if self.content_hash != expected_hash:

            raise ValueError(
                "Content hash mismatch"
            )

        if self.source_type == NewsSourceType.SEC:

            parsed = urlsplit(
                self.source_url
            )

            if (
                parsed.hostname not in {
                    "sec.gov",
                    "www.sec.gov",
                }
                or not parsed.path.startswith(
                    "/Archives/edgar/data/"
                )
            ):

                raise ValueError(
                    "Invalid SEC source URL"
                )

            if self.form not in {
                "8-K",
                "8-K/A",
            }:

                raise ValueError(
                    "Unsupported SEC form"
                )

        return self


class NewsResearchRequest(NewsBaseModel):

    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    tickers: tuple[str, ...] = Field(
        min_length=1,
        max_length=5,
    )

    start_at: datetime

    end_at: datetime

    as_of: datetime

    event_types: tuple[NewsEventType, ...] = ()

    availability_policy: AvailabilityPolicy = (
        AvailabilityPolicy.SOURCE_PUBLICATION
    )

    top_k: int = Field(
        default=20,
        ge=1,
        le=MAX_RESEARCH_ARTICLES,
    )

    @field_validator(
        "start_at",
        "end_at",
        "as_of",
    )
    @classmethod
    def validate_timestamps(cls, value):

        return normalize_utc(value)

    @field_validator("tickers")
    @classmethod
    def validate_scope(cls, values):

        values = tuple(
            normalize_ticker(value)
            for value in values
        )

        if len(values) != len(set(values)):

            raise ValueError(
                "Duplicate companies"
            )

        return values

    @model_validator(mode="after")
    def validate_request(self):

        if not (
            self.start_at
            <= self.end_at
            <= self.as_of
        ):

            raise ValueError(
                "Invalid research period"
            )

        if len(self.event_types) != len(
            set(self.event_types)
        ):

            raise ValueError(
                "Duplicate event types"
            )

        return self
