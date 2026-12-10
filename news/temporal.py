from datetime import (
    datetime,
    date,
    time,
    timezone,
)

from zoneinfo import ZoneInfo


UTC = timezone.utc

EASTERN = ZoneInfo("America/New_York")


def normalize_utc(value: datetime) -> datetime:

    if not isinstance(value, datetime):

        raise ValueError(
            "Expected datetime"
        )

    if (
        value.tzinfo is None
        or value.utcoffset() is None
    ):

        raise ValueError(
            "Timezone-aware timestamp required"
        )

    return value.astimezone(UTC)


def parse_timestamp(value: str) -> datetime:

    parsed = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    return normalize_utc(parsed)


def conservative_date_timestamp(
    value: date,
) -> datetime:

    local = datetime.combine(
        value,
        time.max,
        tzinfo=EASTERN,
    )

    return normalize_utc(local)


def is_available(
    published_at: datetime,
    ingested_at: datetime,
    as_of: datetime,
    require_local_ingestion: bool = False,
) -> bool:

    published_at = normalize_utc(
        published_at
    )

    ingested_at = normalize_utc(
        ingested_at
    )

    as_of = normalize_utc(as_of)

    if ingested_at < published_at:

        return False

    if published_at > as_of:

        return False

    if require_local_ingestion:

        return ingested_at <= as_of

    return True
