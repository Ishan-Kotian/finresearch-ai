"""Finds stored company news for a period. No model calls.

Reads the SEC 8-K metadata and corporate RSS records that `news.ingest`
and `news.corporate.ingest` write. It reports what was published and when;
it does not summarize article bodies or score sentiment.
"""

import re
import time

from agents.news_schemas import (
    NewsAgentRequest,
    NewsAgentResponse,
    NewsItem,
)
from news.corporate.settings import CORPORATE_NEWS_PATH
from news.settings import NEWS_RAW_PATH
from news.temporal import EASTERN
from research.entities import extract_tickers


NEWS_AGENT_LIMITATIONS = [
    "News covers SEC 8-K filings and company feeds only, "
    "not independent journalism.",
    "Records may have been downloaded after the cutoff. "
    "The cutoff applies to publication time.",
]

# https://www.sec.gov/files/form8-k.pdf
SEC_ITEMS = {
    "1.01": "entry into a material agreement",
    "1.02": "termination of a material agreement",
    "1.05": "material cybersecurity incident",
    "2.01": "completed acquisition or disposition of assets",
    "2.02": "results of operations",
    "2.03": "new direct financial obligation",
    "2.05": "exit or disposal costs",
    "2.06": "material impairments",
    "3.02": "unregistered sale of equity",
    "3.03": "changes to security holder rights",
    "4.01": "change of accountant",
    "4.02": "prior financial statements no longer reliable",
    "5.02": "director or officer changes",
    "5.03": "charter or bylaw amendments",
    "5.07": "shareholder vote results",
    "7.01": "Regulation FD disclosure",
    "8.01": "other events",
    "9.01": "financial statements and exhibits",
}

STOPWORDS = frozenset(
    """a about an and any are as at by did do does for from had has have how
    in is it its latest news of on or over recent recently say show since
    that the their there they this to was were what when which who with
    announce announced announcement announcements company companies""".split()
)


def keywords(text):
    words = re.findall(r"[a-z0-9][a-z0-9&.-]*", text.lower())
    return {word for word in words if len(word) > 2} - STOPWORDS


def describe_sec_items(items):
    names = [
        SEC_ITEMS.get(item, f"item {item}")
        for item in items
        # Exhibits accompany most filings and say nothing on their own.
        if item != "9.01" or len(items) == 1
    ]
    return "; ".join(names)


def load_sec_news(path=NEWS_RAW_PATH):
    from news.ingest import load_existing

    if not path.exists():
        return None

    items = []
    for article in load_existing(path):
        description = describe_sec_items(article.sec_items)
        title = f"Form {article.form}"
        if description:
            title += f": {description}"
        for ticker in article.tickers:
            items.append(
                (
                    article.published_at,
                    NewsItem(
                        article_id=article.article_id,
                        ticker=ticker,
                        kind="sec_filing",
                        title=title,
                        published_date=(
                            article.published_at.astimezone(EASTERN).date()
                        ),
                        source_name=article.source_name,
                        source_url=article.source_url,
                    ),
                )
            )
    return items


def load_corporate_news(path=CORPORATE_NEWS_PATH):
    from news.corporate.ingest import load_records

    if not path.exists():
        return None

    return [
        (
            article.published_at,
            NewsItem(
                article_id=article.article_id,
                ticker=article.ticker,
                kind="company_announcement",
                title=" ".join(article.title.split()),
                published_date=(
                    article.published_at.astimezone(EASTERN).date()
                ),
                source_name=article.publisher,
                source_url=article.source_url,
            ),
        )
        for article in load_records(path).values()
    ]


class NewsAnalystAgent:
    def __init__(self, loaders=None):
        self.loaders = loaders or {
            "SEC 8-K": load_sec_news,
            "Corporate feed": load_corporate_news,
        }

    def research(self, request: NewsAgentRequest) -> NewsAgentResponse:
        started = time.perf_counter()

        def finish(status, items=(), warnings=()):
            return NewsAgentResponse(
                question=request.question,
                tickers=request.tickers,
                as_of=request.as_of,
                status=status,
                items=list(items),
                warnings=list(warnings),
                limitations=NEWS_AGENT_LIMITATIONS,
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        if not request.tickers:
            return finish(
                "clarification_required",
                warnings=["Specify at least one company"],
            )
        if not set(extract_tickers(request.question)) <= set(
            request.tickers
        ):
            return finish(
                "blocked",
                warnings=["Question names a company outside the scope"],
            )
        if not request.start_date <= request.end_date <= request.as_of:
            return finish("blocked", warnings=["Invalid news period"])

        records = []
        warnings = []
        for name, load in self.loaders.items():
            loaded = load()
            if loaded is None:
                warnings.append(f"{name} news has not been ingested")
            else:
                records.extend(loaded)

        if len(warnings) == len(self.loaders):
            return finish("unavailable", warnings=warnings)

        wanted = keywords(request.question)
        selected = []
        for ticker in request.tickers:
            matches = [
                (published, item)
                for published, item in records
                if item.ticker == ticker
                and request.start_date
                <= item.published_date
                <= request.end_date
            ]
            if not matches:
                warnings.append(f"No stored news for {ticker} in the period")
                continue
            matches.sort(
                key=lambda pair: (
                    len(wanted & keywords(pair[1].title)),
                    pair[0],
                    pair[1].article_id,
                ),
                reverse=True,
            )
            selected.extend(item for _, item in matches[: request.top_k])

        if not selected:
            return finish("no_results", warnings=warnings)
        return finish(
            "partial" if warnings else "success", selected, warnings
        )
