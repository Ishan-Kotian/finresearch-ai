from urllib.parse import urljoin

from bs4 import BeautifulSoup

from news.corporate.schemas import validate_source_url


def discover_feed_urls(ticker, page_url, content):

    soup = BeautifulSoup(content, "lxml")

    discovered = set()

    for link in soup.find_all("link", href=True):

        content_type = link.get("type", "").lower()

        if content_type not in (
            "application/rss+xml",
            "application/atom+xml",
        ):
            continue

        try:

            url = validate_source_url(
                urljoin(page_url, link["href"]),
                ticker,
            )

            discovered.add(url)

        except ValueError:
            continue

    return sorted(discovered)
