from datetime import date, datetime, timezone
from copy import deepcopy

import pytest

from news.identity import (
    make_article_id,
    make_content_hash,
)
from news.temporal import (
    normalize_utc,
    parse_timestamp,
    conservative_date_timestamp,
    is_available,
)
from news.schemas import NewsArticle, NewsResearchRequest
from news.taxonomy import NewsEventType, TimestampPrecision
from news.sources.sec import SECNewsSource
from news.ingest import (
    merge_records,
    save_records,
    load_existing,
)

UTC = timezone.utc

PUBLISHED = datetime(2025, 5, 28, 20, 30, tzinfo=UTC)
INGESTED = datetime(2025, 5, 28, 21, 0, tzinfo=UTC)


def article_data():
    source = "SEC EDGAR"
    accession = "0001045810-25-000001"
    title = "NVDA Form 8-K"

    return {
        "article_id": make_article_id(source, accession),
        "source_record_id": accession,
        "source_name": source,
        "source_type": "sec",
        "source_url": (
            "https://www.sec.gov/Archives/edgar/data/"
            "1045810/000104581025000001/example.htm"
        ),
        "title": title,
        "published_at": PUBLISHED,
        "ingested_at": INGESTED,
        "timestamp_precision": "exact",
        "tickers": ["NVDA"],
        "content_hash": make_content_hash(title),
        "form": "8-K",
        "sec_items": ["2.02", "9.01"],
    }


def make_article(**changes):
    data = article_data()
    data.update(changes)
    return NewsArticle.model_validate(data)


def make_request(**changes):
    data = {
        "question": "What did NVIDIA disclose?",
        "tickers": ["NVDA"],
        "start_at": datetime(2025, 1, 1, tzinfo=UTC),
        "end_at": PUBLISHED,
        "as_of": INGESTED,
    }
    data.update(changes)
    return NewsResearchRequest.model_validate(data)


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setenv(
        "SEC_USER_AGENT",
        "Test User test@example.com",
    )
    return SECNewsSource()


@pytest.fixture
def sec_payload():
    return {
        "cik": "1045810",
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0001045810-25-000001",
                    "0001045810-25-000002",
                ],
                "filingDate": [
                    "2025-05-28",
                    "2025-05-29",
                ],
                "form": ["8-K", "10-Q"],
                "primaryDocument": [
                    "event.htm",
                    "quarterly.htm",
                ],
                "acceptanceDateTime": [
                    "2025-05-28T20:30:00Z",
                    "2025-05-29T20:30:00Z",
                ],
                "items": ["2.02,9.01", ""],
            }
        },
    }


def parse(source, payload, **changes):
    arguments = {
        "ticker": "NVDA",
        "payload": payload,
        "start_date": date(2025, 1, 1),
        "end_date": date(2025, 12, 31),
        "ingested_at": datetime(2025, 6, 1, tzinfo=UTC),
    }
    arguments.update(changes)
    return source.parse_submissions(**arguments)


def test_event_taxonomy():
    assert len(NewsEventType) == 18


def test_stable_article_id():
    assert make_article_id(
        "SEC EDGAR", "abc"
    ) == make_article_id("sec edgar", "abc")


def test_different_source_ids():
    assert make_article_id(
        "SEC", "abc"
    ) != make_article_id("SEC", "def")


def test_normalized_content_hash():
    assert make_content_hash(
        "Revenue  increased"
    ) == make_content_hash("Revenue increased")


def test_changed_content_hash():
    assert make_content_hash(
        "Revenue increased"
    ) != make_content_hash("Revenue decreased")


def test_timezone_normalization():
    assert parse_timestamp(
        "2025-05-28T16:30:00-04:00"
    ) == PUBLISHED


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError):
        normalize_utc(datetime(2025, 1, 1))


def test_date_only_summer():
    value = conservative_date_timestamp(date(2025, 7, 1))
    assert value.date() == date(2025, 7, 2)
    assert value.hour == 3


def test_date_only_winter():
    value = conservative_date_timestamp(date(2025, 1, 1))
    assert value.hour == 4


def test_publication_eligibility():
    assert is_available(PUBLISHED, INGESTED, PUBLISHED)


def test_local_ingestion_eligibility():
    assert not is_available(
        PUBLISHED,
        INGESTED,
        PUBLISHED,
        require_local_ingestion=True,
    )


def test_future_publication():
    assert not is_available(
        PUBLISHED,
        INGESTED,
        datetime(2025, 5, 28, 20, tzinfo=UTC),
    )


def test_invalid_ingestion_order():
    assert not is_available(
        INGESTED, PUBLISHED, INGESTED
    )


def test_valid_article():
    assert make_article().tickers == ("NVDA",)


def test_article_json_roundtrip():
    article = make_article()
    assert NewsArticle.model_validate_json(
        article.model_dump_json()
    ) == article


@pytest.mark.parametrize(
    "changes",
    [
        {"tickers": ["INTC"]},
        {"tickers": ["NVDA", "NVDA"]},
        {"tickers": []},
        {"article_id": "a" * 64},
        {"content_hash": "b" * 64},
        {"source_url": "http://sec.gov/test"},
        {"source_url": "https://example.com/test"},
        {"source_url": "https://sec.gov@evil.com/test"},
        {"source_url": "https://sec.gov/other/test"},
        {"form": "10-K"},
        {"title": "Changed title"},
        {"ingested_at": datetime(2025, 1, 1, tzinfo=UTC)},
    ],
)
def test_invalid_articles(changes):
    with pytest.raises(ValueError):
        make_article(**changes)


def test_valid_research_request():
    assert make_request().top_k == 20


@pytest.mark.parametrize(
    "changes",
    [
        {"tickers": ["NVDA", "NVDA"]},
        {"tickers": ["INTC"]},
        {"top_k": 0},
        {"top_k": 101},
        {"as_of": datetime(2025, 1, 1, tzinfo=UTC)},
        {"event_types": ["earnings", "earnings"]},
    ],
)
def test_invalid_research_request(changes):
    with pytest.raises(ValueError):
        make_request(**changes)


def test_sec_form_filter(source, sec_payload):
    articles = parse(source, sec_payload)
    assert len(articles) == 1
    assert articles[0].form == "8-K"


def test_sec_item_extraction(source, sec_payload):
    article = parse(source, sec_payload)[0]
    assert article.sec_items == ("2.02", "9.01")


def test_sec_source_url(source, sec_payload):
    article = parse(source, sec_payload)[0]
    assert article.source_url.endswith(
        "/000104581025000001/event.htm"
    )


def test_sec_company_identity(source, sec_payload):
    payload = deepcopy(sec_payload)
    payload["cik"] = "320193"

    with pytest.raises(ValueError):
        parse(source, payload)


def test_sec_date_filter(source, sec_payload):
    assert parse(
        source,
        sec_payload,
        start_date=date(2025, 6, 1),
    ) == []


def test_sec_date_only_fallback(source, sec_payload):
    payload = deepcopy(sec_payload)
    del payload["filings"]["recent"]["acceptanceDateTime"]

    article = parse(source, payload)[0]

    assert article.timestamp_precision == (
        TimestampPrecision.DATE_ONLY
    )


def test_sec_future_record(source, sec_payload):
    assert parse(
        source,
        sec_payload,
        ingested_at=datetime(
            2025, 5, 28, 20, tzinfo=UTC
        ),
    ) == []


def test_sec_misaligned_arrays(source, sec_payload):
    payload = deepcopy(sec_payload)
    payload["filings"]["recent"]["filingDate"] = []

    with pytest.raises(ValueError):
        parse(source, payload)


def test_sec_invalid_document(source, sec_payload):
    payload = deepcopy(sec_payload)
    payload["filings"]["recent"]["primaryDocument"][0] = (
        "../bad.htm"
    )

    with pytest.raises(ValueError):
        parse(source, payload)


def test_duplicate_merge():
    article = make_article()
    assert len(merge_records([article], [article])) == 1


def test_preserve_earliest_ingestion():
    article = make_article()

    later = make_article(
        ingested_at=datetime(2025, 6, 1, tzinfo=UTC)
    )

    records = merge_records([later], [article])
    assert records[0].ingested_at == INGESTED


def test_conflicting_content_blocked():
    original = make_article()

    changed = make_article(
        title="Updated title",
        content_hash=make_content_hash("Updated title"),
    )

    with pytest.raises(ValueError):
        merge_records([original], [changed])


def test_atomic_storage_roundtrip(tmp_path):
    path = tmp_path / "news.jsonl"
    article = make_article()

    save_records([article], path)

    assert load_existing(path) == [article]


def test_empty_storage(tmp_path):
    assert load_existing(tmp_path / "missing.jsonl") == []
