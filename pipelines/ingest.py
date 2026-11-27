import json
import logging
import time
from datetime import datetime, timezone

import requests
import yfinance as yf

from config.settings import (
    SEC_DIR,
    FILINGS_DIR,
    MARKET_DIR,
    COMPANIES,
    SEC_USER_AGENT,
    SEC_DATA_URL,
    SEC_ARCHIVE_URL,
    START_DATE,
    FILINGS_PER_COMPANY,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

# Reusable HTTP session
session = requests.Session()

session.headers.update({
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
})


def fetch(url):
    """Download SEC data with retries and rate limiting."""

    for attempt in range(4):

        time.sleep(0.35)

        try:
            response = session.get(url, timeout=60)

            if response.status_code == 403:
                raise PermissionError(
                    "SEC access denied. Check SEC_USER_AGENT."
                )

            if response.status_code in (
                429, 500, 502, 503, 504
            ):
                time.sleep(2 ** attempt)
                continue

            response.raise_for_status()

            return response

        except requests.RequestException:
            if attempt == 3:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError(f"Download failed: {url}")


def save_json(payload, path):
    """Save raw JSON data."""

    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def ingest_sec(ticker, cik):
    """Download SEC financial facts and filings."""

    logger.info("Downloading SEC data for %s", ticker)

    submissions_url = (
        f"{SEC_DATA_URL}/submissions/CIK{cik}.json"
    )

    facts_url = (
        f"{SEC_DATA_URL}/api/xbrl/"
        f"companyfacts/CIK{cik}.json"
    )

    submissions = fetch(submissions_url).json()
    facts = fetch(facts_url).json()

    save_json(
        submissions,
        SEC_DIR / f"{ticker}_submissions.json",
    )

    save_json(
        facts,
        SEC_DIR / f"{ticker}_facts.json",
    )

    recent = submissions["filings"]["recent"]

    company_dir = FILINGS_DIR / ticker
    company_dir.mkdir(parents=True, exist_ok=True)

    records = []

    indices = sorted(
        range(len(recent["form"])),
        key=lambda i: recent["filingDate"][i],
        reverse=True,
    )

    for i in indices:

        form = recent["form"][i]
        filing_date = recent["filingDate"][i]

        if form not in ("10-K", "10-Q"):
            continue

        if filing_date < START_DATE:
            continue

        accession = recent["accessionNumber"][i]
        document = recent["primaryDocument"][i]

        accession_clean = accession.replace("-", "")

        url = (
            f"{SEC_ARCHIVE_URL}/{int(cik)}/"
            f"{accession_clean}/{document}"
        )

        filename = f"{accession}.html"
        path = company_dir / filename

        if not path.exists():
            response = fetch(url)
            path.write_bytes(response.content)

        records.append({
            "ticker": ticker,
            "cik": cik,
            "form": form,
            "filing_date": filing_date,
            "report_date": recent["reportDate"][i],
            "accession": accession,
            "source_url": url,
            "local_path": f"{ticker}/{filename}",
        })

        logger.info(
            "Saved %s | %s | %s",
            ticker,
            form,
            filing_date,
        )

        if len(records) >= FILINGS_PER_COMPANY:
            break

    save_json(
        records,
        SEC_DIR / f"{ticker}_filing_index.json",
    )

    logger.info(
        "Downloaded %s filings for %s",
        len(records),
        ticker,
    )


def ingest_market(ticker):
    """Download historical daily stock prices."""

    logger.info(
        "Downloading market data for %s", ticker
    )

    df = yf.download(
        ticker,
        start=START_DATE,
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        threads=False,
        progress=False,
        timeout=30,
    )

    if df.empty:
        raise ValueError(
            f"No market data returned for {ticker}"
        )

    df = df.reset_index()

    df.columns = [
        str(col).lower().replace(" ", "_")
        for col in df.columns
    ]

    required_columns = {
        "date", "open", "high", "low",
        "close", "adj_close", "volume"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing market columns: {missing}"
        )

    df["ticker"] = ticker

    df["ingested_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    df.to_csv(
        MARKET_DIR / f"{ticker}.csv",
        index=False,
    )

    logger.info(
        "Saved %s market records for %s",
        len(df),
        ticker,
    )


def main():

    if not SEC_USER_AGENT or "example.com" in SEC_USER_AGENT:
        raise ValueError(
            "Configure your SEC_USER_AGENT in .env"
        )

    failures = []

    for ticker, cik in COMPANIES.items():

        try:
            ingest_sec(ticker, cik)

        except Exception:
            logger.exception("SEC ingestion failed: %s", ticker)
            failures.append(f"{ticker}: SEC")

        try:
            ingest_market(ticker)

        except Exception:
            logger.exception("Market ingestion failed: %s", ticker)
            failures.append(f"{ticker}: market")

    if failures:
        raise RuntimeError(
            "Incomplete ingestion: " + ", ".join(failures)
        )

    logger.info("Bronze ingestion completed successfully.")


if __name__ == "__main__":
    main()