from datetime import date, datetime, timezone

import pytest
from test_corporate_news import ARTICLE_URL, parse, rss

from agents.news_schemas import NewsAgentRequest
from agents.nodes.news_analyst import (
    NewsAnalystAgent,
    describe_sec_items,
    load_corporate_news,
    load_sec_news,
)
from news.corporate.ingest import save_records as save_corporate
from news.identity import make_article_id, make_content_hash
from news.ingest import save_records as save_sec
from news.schemas import NewsArticle


def sec_article():
    title = "AAPL Form 8-K filed 2025-05-01"
    return NewsArticle(
        article_id=make_article_id("SEC EDGAR", "0000320193-25-000001"),
        source_record_id="0000320193-25-000001",
        source_name="SEC EDGAR",
        source_type="sec",
        source_url=(
            "https://www.sec.gov/Archives/edgar/data/320193/1/a.htm"
        ),
        title=title,
        # Evening of May 1 in New York, already May 2 in UTC.
        published_at=datetime(2025, 5, 2, 1, tzinfo=timezone.utc),
        ingested_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
        timestamp_precision="exact",
        tickers=("AAPL",),
        content_hash=make_content_hash(title, None),
        form="8-K",
        sec_items=("2.02", "9.01"),
    )


@pytest.fixture
def agent(tmp_path):
    sec, corporate = tmp_path / "sec.jsonl", tmp_path / "corporate.jsonl"
    save_sec([sec_article()], sec)
    records, _ = parse(rss(title="Apple opens a new store"))
    save_corporate({item.article_id: item for item in records}, corporate)
    return NewsAnalystAgent(
        {
            "SEC 8-K": lambda: load_sec_news(sec),
            "Corporate feed": lambda: load_corporate_news(corporate),
        }
    )


def request(question="Apple news", **fields):
    values = {
        "tickers": ["AAPL"],
        "as_of": date(2025, 6, 30),
        "start_date": date(2025, 4, 1),
        "end_date": date(2025, 6, 30),
        **fields,
    }
    return NewsAgentRequest(question=question, **values)


def test_reads_both_stored_sources(agent):
    response = agent.research(request())
    assert response.status == "success"
    assert {item.kind for item in response.items} == {
        "sec_filing", "company_announcement",
    }
    assert any(item.source_url == ARTICLE_URL for item in response.items)


def test_filing_date_uses_new_york_time(agent):
    items = agent.research(request()).items
    filing = next(item for item in items if item.kind == "sec_filing")
    assert filing.published_date == date(2025, 5, 1)
    assert filing.title == "Form 8-K: results of operations"


def test_question_words_rank_first(agent):
    items = agent.research(request("Apple results of operations")).items
    assert items[0].kind == "sec_filing"
    items = agent.research(request("Apple store news")).items
    assert items[0].kind == "company_announcement"


def test_period_is_applied(agent):
    response = agent.research(request(end_date=date(2025, 5, 10)))
    assert [item.kind for item in response.items] == ["sec_filing"]


def test_no_match_is_reported(agent):
    response = agent.research(
        request("AMD news", tickers=["AMD"])
    )
    assert response.status == "no_results"
    assert response.items == []


def test_scope_and_period_guards(agent):
    assert agent.research(request("NVDA news")).status == "blocked"
    late = request(as_of=date(2025, 5, 1))
    assert agent.research(late).status == "blocked"


def test_not_ingested(tmp_path):
    missing = tmp_path / "none.jsonl"
    agent = NewsAnalystAgent({"SEC 8-K": lambda: load_sec_news(missing)})
    assert agent.research(request()).status == "unavailable"


def test_sec_item_descriptions():
    assert describe_sec_items(("5.02", "9.01")) == (
        "director or officer changes"
    )
    assert describe_sec_items(("9.01",)) == (
        "financial statements and exhibits"
    )
    assert describe_sec_items(("6.99",)) == "item 6.99"
