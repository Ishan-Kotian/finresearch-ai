import os
import time
import re

from pathlib import Path
from urllib.parse import urlsplit

import requests

from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from news.documents.settings import (
    REQUEST_TIMEOUT,
    REQUEST_INTERVAL,
    MAX_RESPONSE_BYTES,
)


load_dotenv(
    dotenv_path=Path(__file__).resolve().parents[2] / ".env"
)


class SECDocumentClient:

    def __init__(self, session=None):

        user_agent = os.getenv(
            "SEC_USER_AGENT", ""
        ).strip()

        if "@" not in user_agent:
            raise ValueError("Configure SEC_USER_AGENT")

        self.session = (
            session if session is not None
            else requests.Session()
        )

        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml",
        })

        retry = Retry(
            total=3,
            connect=3,
            read=2,
            status=3,
            backoff_factor=1,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
        )

        self.session.mount(
            "https://",
            HTTPAdapter(max_retries=retry),
        )

        self.last_request = 0.0

    def validate_url(self, url):

        parsed = urlsplit(url)

        if (
            parsed.scheme != "https"
            or parsed.netloc != "www.sec.gov"
            or parsed.query
            or parsed.fragment
            or not re.fullmatch(
                r"/Archives/edgar/data/\d+/\d{18}/"
                r"[A-Za-z0-9_.-]+",
                parsed.path,
            )
            or parsed.path.rsplit("/", 1)[-1]
            in {".", ".."}
        ):
            raise ValueError("Unsafe SEC document URL")

    def throttle(self):

        elapsed = time.monotonic() - self.last_request

        remaining = REQUEST_INTERVAL - elapsed

        if remaining > 0:
            time.sleep(remaining)

        self.last_request = time.monotonic()

    def fetch(self, url):

        self.validate_url(url)

        self.throttle()

        with self.session.get(
            url,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=False,
        ) as response:

            if response.status_code != 200:

                response.raise_for_status()

                raise ValueError(
                    f"Unexpected HTTP status: "
                    f"{response.status_code}"
                )

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if not any(
                item in content_type
                for item in (
                    "text/html",
                    "application/xhtml+xml",
                )
            ):
                raise ValueError(
                    "Unsupported response content type"
                )

            length = response.headers.get(
                "Content-Length"
            )

            if length and int(length) > MAX_RESPONSE_BYTES:
                raise ValueError("Response too large")

            chunks = []
            total = 0

            for chunk in response.iter_content(
                chunk_size=65536
            ):

                total += len(chunk)

                if total > MAX_RESPONSE_BYTES:
                    raise ValueError("Response too large")

                chunks.append(chunk)

            content = b"".join(chunks)

            if not content:
                raise ValueError("Empty SEC response")

            return content
