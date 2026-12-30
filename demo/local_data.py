"""Download and prepare the SEC figures the public demo reads.

    python -m demo.local_data

One download per company. No filing text, share prices or news.
"""

import json
import time

import requests

from config import settings


def download(session, ticker, cik):
    url = f"{settings.SEC_DATA_URL}/api/xbrl/companyfacts/CIK{cik}.json"
    for attempt in range(4):
        # The SEC allows ten requests a second. This stays far below that.
        time.sleep(0.35 if attempt == 0 else 2**attempt)
        try:
            reply = session.get(url, timeout=60)
        except requests.RequestException:
            continue
        if reply.status_code == 403:
            raise SystemExit(
                "The SEC refused the download. Check that SEC_USER_AGENT in "
                ".env holds your real name and email."
            )
        if reply.ok:
            return reply.json()
    raise SystemExit(f"Could not download {ticker} from the SEC. Try again.")


def main():
    contact = settings.SEC_USER_AGENT
    if "@" not in contact or "example.com" in contact:
        raise SystemExit("Put your name and email in SEC_USER_AGENT in .env")

    session = requests.Session()
    session.headers["User-Agent"] = contact
    for ticker, cik in settings.COMPANIES.items():
        print(f"Downloading {ticker} from the SEC", flush=True)
        path = settings.SEC_DIR / f"{ticker}_facts.json"
        path.write_text(
            json.dumps(download(session, ticker, cik)), encoding="utf-8"
        )

    from pipelines.prepare import prepare_financial_facts

    prepare_financial_facts()


if __name__ == "__main__":
    main()
