import os
import re
import time

from datetime import (
    datetime,
    date,
    timezone,
)

from urllib.parse import quote

import requests

from dotenv import load_dotenv

from news.settings import (
    COMPANY_CIKS,
    SEC_SUBMISSIONS_URL,
    SEC_ARCHIVE_URL,
    SEC_REQUEST_TIMEOUT,
    SEC_REQUEST_INTERVAL,
    SUPPORTED_SEC_FORMS,
    MAX_ARTICLES_PER_COMPANY,
)

from news.schemas import NewsArticle

from news.taxonomy import (
    NewsSourceType,
    ContentRights,
    TimestampPrecision,
)

from news.identity import (
    make_article_id,
    make_content_hash,
)

from news.temporal import (
    parse_timestamp,
    conservative_date_timestamp,
)


load_dotenv()


class SECNewsSource:

    def __init__(self, session=None):

        user_agent = os.getenv(
            "SEC_USER_AGENT",
            "",
        ).strip()

        if not user_agent or "@" not in user_agent:

            raise ValueError(
                "Configure SEC_USER_AGENT with "
                "your name and contact email"
            )

        self.session = (
            session
            if session is not None
            else requests.Session()
        )

        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "application/json",
        })

    def fetch_submissions(self, ticker):

        ticker = ticker.strip().upper()

        if ticker not in COMPANY_CIKS:

            raise ValueError(
                "Unsupported company"
            )

        cik = COMPANY_CIKS[ticker]

        url = (
            SEC_SUBMISSIONS_URL
            + f"CIK{cik}.json"
        )

        time.sleep(
            SEC_REQUEST_INTERVAL
        )

        response = self.session.get(
            url,
            timeout=SEC_REQUEST_TIMEOUT,
        )

        response.raise_for_status()

        payload = response.json()

        if int(payload["cik"]) != int(cik):

            raise ValueError(
                "SEC company identity mismatch"
            )

        return payload

    def parse_submissions(
        self,
        ticker,
        payload,
        start_date,
        end_date,
        ingested_at=None,
        limit=MAX_ARTICLES_PER_COMPANY,
    ):

        ticker = ticker.strip().upper()

        if ticker not in COMPANY_CIKS:

            raise ValueError(
                "Unsupported company"
            )

        if not 1 <= limit <= MAX_ARTICLES_PER_COMPANY:

            raise ValueError(
                "Invalid article limit"
            )

        if start_date > end_date:

            raise ValueError(
                "Invalid date range"
            )

        cik = COMPANY_CIKS[ticker]

        if int(payload["cik"]) != int(cik):

            raise ValueError(
                "SEC company identity mismatch"
            )

        ingested_at = (
            ingested_at
            if ingested_at is not None
            else datetime.now(timezone.utc)
        )

        recent = payload["filings"]["recent"]

        required = (
            "accessionNumber",
            "filingDate",
            "form",
            "primaryDocument",
        )

        count = len(recent["form"])

        for field in required:

            if len(recent[field]) != count:

                raise ValueError(
                    f"Misaligned SEC field: {field}"
                )

        for field in (
            "acceptanceDateTime",
            "items",
        ):

            if (
                field in recent
                and len(recent[field]) != count
            ):

                raise ValueError(
                    f"Misaligned SEC field: {field}"
                )

        records = []

        for index in range(count):

            form = recent["form"][index]

            if form not in SUPPORTED_SEC_FORMS:

                continue

            filing_date = date.fromisoformat(
                recent["filingDate"][index]
            )

            if not (
                start_date
                <= filing_date
                <= end_date
            ):

                continue

            accession = recent[
                "accessionNumber"
            ][index]

            if not re.fullmatch(
                r"\d{10}-\d{2}-\d{6}",
                accession,
            ):

                raise ValueError(
                    "Invalid SEC accession"
                )

            document = recent[
                "primaryDocument"
            ][index]

            if not re.fullmatch(
                r"[A-Za-z0-9_.-]+",
                document,
            ) or document in {".", ".."}:

                raise ValueError(
                    "Invalid SEC document name"
                )

            acceptance = recent.get(
                "acceptanceDateTime",
                [""] * count,
            )[index]

            if acceptance:

                published_at = parse_timestamp(
                    acceptance
                )

                precision = (
                    TimestampPrecision.EXACT
                )

            else:

                published_at = (
                    conservative_date_timestamp(
                        filing_date
                    )
                )

                precision = (
                    TimestampPrecision.DATE_ONLY
                )

            if published_at > ingested_at:

                # Do not publish records whose
                # conservative availability time
                # has not yet arrived.
                continue

            raw_items = recent.get(
                "items",
                [""] * count,
            )[index] or ""

            items = tuple(dict.fromkeys(
                re.findall(
                    r"\b\d{1,2}\.\d{2}\b",
                    raw_items,
                )
            ))

            source_url = (
                SEC_ARCHIVE_URL
                + str(int(cik))
                + "/"
                + accession.replace("-", "")
                + "/"
                + quote(document, safe="")
            )

            title = (
                f"{ticker} Form {form} "
                f"filed {filing_date.isoformat()}"
            )

            if items:

                title += (
                    " — Items "
                    + ", ".join(items)
                )

            source_name = "SEC EDGAR"

            records.append(
                NewsArticle(
                    article_id=make_article_id(
                        source_name,
                        accession,
                    ),
                    source_record_id=accession,
                    source_name=source_name,
                    source_type=NewsSourceType.SEC,
                    source_url=source_url,
                    title=title,
                    summary=None,
                    published_at=published_at,
                    ingested_at=ingested_at,
                    timestamp_precision=precision,
                    tickers=(ticker,),
                    content_hash=make_content_hash(
                        title,
                        None,
                    ),
                    content_rights=(
                        ContentRights.METADATA_ONLY
                    ),
                    form=form,
                    sec_items=items,
                    metadata={
                        "cik": cik,
                        "filing_date": (
                            filing_date.isoformat()
                        ),
                        "primary_document": document,
                        "title_origin": (
                            "generated_from_sec_metadata"
                        ),
                    },
                )
            )

        records.sort(
            key=lambda item: (
                item.published_at,
                item.article_id,
            ),
            reverse=True,
        )

        return records[:limit]

    def fetch(
        self,
        ticker,
        start_date,
        end_date,
        limit=MAX_ARTICLES_PER_COMPANY,
    ):

        payload = self.fetch_submissions(
            ticker
        )

        return self.parse_submissions(
            ticker=ticker,
            payload=payload,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )
