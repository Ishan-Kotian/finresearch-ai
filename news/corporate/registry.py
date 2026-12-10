import argparse
import json

from datetime import datetime, timezone

from news.corporate.client import CorporateHTTPClient
from news.corporate.discovery import discover_feed_urls
from news.corporate.parser import parse_feed

from news.corporate.settings import (
    COMPANY_SOURCES,
    FEED_REGISTRY_PATH,
    MAX_FEEDS_PER_COMPANY,
)

from news.documents.pipeline import atomic_write


def build_registry(tickers, client=None):

    client = client or CorporateHTTPClient()

    verified = []
    errors = []

    for ticker in tickers:

        config = COMPANY_SOURCES[ticker]

        candidates = set(config["candidates"])

        for page in config["pages"]:

            try:

                content, final_url = client.fetch(
                    ticker, page
                )

                candidates.update(
                    discover_feed_urls(
                        ticker,
                        final_url,
                        content,
                    )
                )

            except Exception as error:

                errors.append({
                    "ticker": ticker,
                    "url": page,
                    "stage": "discovery",
                    "error": str(error),
                })

        accepted = 0
        seen = set()

        for url in sorted(candidates):

            if accepted >= MAX_FEEDS_PER_COMPANY:
                break

            try:

                content, final_url = client.fetch(
                    ticker, url
                )

                feed = parse_feed(content)

                if final_url in seen:
                    continue

                seen.add(final_url)

                verified.append({
                    "ticker": ticker,
                    "feed_url": final_url,
                    "feed_title": feed.feed.get("title", ""),
                    "format": feed.version,
                    "entries": len(feed.entries),
                    "validated_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                })

                accepted += 1

                print(
                    f"{ticker}: VERIFIED {final_url}",
                    flush=True,
                )

            except Exception as error:

                errors.append({
                    "ticker": ticker,
                    "url": url,
                    "stage": "validation",
                    "error": str(error),
                })

    covered = {
        item["ticker"]
        for item in verified
    }

    return {
        "status": (
            "success" if covered == set(tickers)
            else "partial" if verified
            else "unavailable"
        ),
        "requested_tickers": list(tickers),
        "verified_feeds": verified,
        "missing_tickers": sorted(
            set(tickers) - covered
        ),
        "errors": errors,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tickers",
        nargs="+",
        choices=list(COMPANY_SOURCES),
        default=list(COMPANY_SOURCES),
    )

    args = parser.parse_args()

    report = build_registry(
        list(dict.fromkeys(args.tickers))
    )

    atomic_write(
        FEED_REGISTRY_PATH,
        json.dumps(report, indent=2).encode("utf-8"),
    )

    print(json.dumps(report, indent=2))

    if not report["verified_feeds"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
