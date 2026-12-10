import time

from urllib.parse import urljoin

import requests

from news.corporate.schemas import validate_source_url

from news.corporate.settings import (
    REQUEST_TIMEOUT,
    REQUEST_INTERVAL,
    MAX_RESPONSE_BYTES,
)


class CorporateHTTPClient:

    def __init__(self, session=None):

        self.session = (
            session if session is not None
            else requests.Session()
        )

        self.session.headers.update({
            "User-Agent": "FinResearchAI/1.0 Research Feed Reader",
            "Accept": (
                "application/rss+xml,"
                "application/atom+xml,"
                "application/xml,"
                "text/xml,"
                "text/html"
            ),
        })

        self.last_request = 0.0

    def throttle(self):

        elapsed = time.monotonic() - self.last_request

        remaining = REQUEST_INTERVAL - elapsed

        if remaining > 0:
            time.sleep(remaining)

        self.last_request = time.monotonic()

    def fetch(self, ticker, url):

        current = validate_source_url(url, ticker)

        for _ in range(4):

            self.throttle()

            with self.session.get(
                current,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
                stream=True,
            ) as response:

                if response.status_code in (
                    301, 302, 303, 307, 308
                ):

                    location = response.headers.get(
                        "Location"
                    )

                    if not location:
                        raise ValueError("Missing redirect URL")

                    current = validate_source_url(
                        urljoin(current, location),
                        ticker,
                    )

                    continue

                if response.status_code != 200:

                    response.raise_for_status()

                    raise ValueError(
                        f"Unexpected status: {response.status_code}"
                    )

                chunks = []
                size = 0

                for chunk in response.iter_content(
                    chunk_size=65536
                ):

                    size += len(chunk)

                    if size > MAX_RESPONSE_BYTES:
                        raise ValueError("Response exceeds limit")

                    chunks.append(chunk)

                content = b"".join(chunks)

                if not content:
                    raise ValueError("Empty response")

                return content, current

        raise ValueError("Too many redirects")
