import json

from collections import Counter
from urllib.parse import urlparse

import pandas as pd

from config.settings import FILINGS_DIR, COMPANIES

from segments.settings import (
    FILING_INDEX_PATH,
    SEGMENT_FACTS_PATH,
    SEGMENT_AUDIT_PATH,
    SEGMENT_OUTPUT_DIR,
)

from segments.xbrl_parser import parse_filing


def main():

    index = pd.read_parquet(
        FILING_INDEX_PATH
    )

    print("Filing index columns:", index.columns.tolist())

    required = {
        "ticker",
        "accession",
        "form",
        "filing_date",
        "local_path",
    }

    missing = required - set(index.columns)

    if missing:
        raise ValueError(f"Missing metadata: {missing}")

    root = FILINGS_DIR.resolve()

    records = []

    totals = Counter()

    reports = []

    for row in index.to_dict("records"):

        ticker = row["ticker"]

        if ticker not in COMPANIES:
            continue

        if row["form"] not in {"10-K", "10-Q"}:
            continue

        path = (root / row["local_path"]).resolve()

        if not path.is_relative_to(root):
            raise ValueError("Invalid filing path")

        if not path.is_file():
            raise FileNotFoundError(path)

        accession = str(row["accession"])

        cik = COMPANIES[ticker]

        url = row.get("source_url")

        if not isinstance(url, str) or not url:

            url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(cik)}/{accession.replace('-', '')}/"
                f"{accession}-index.html"
            )

        parsed = urlparse(url)

        if (
            parsed.scheme != "https"
            or parsed.netloc not in {
                "sec.gov", "www.sec.gov"
            }
            or not parsed.path.startswith("/Archives/")
        ):
            raise ValueError("Invalid SEC source URL")

        facts, audit = parse_filing(
            path.read_bytes(),
            ticker=ticker,
            cik=cik,
            accession=accession,
            form=row["form"],
            filing_date=pd.Timestamp(
                row["filing_date"]
            ).date(),
            source_url=url,
        )

        totals.update(audit)

        for fact in facts:

            record = fact.model_dump(mode="json")

            record["dimensions"] = json.dumps(
                record["dimensions"],
                sort_keys=True,
            )

            records.append(record)

        reports.append({
            "ticker": ticker,
            "accession": accession,
            **audit,
        })

        print(
            ticker,
            accession,
            f"accepted={len(facts)}",
            f"dimensional={audit.get('dimensional_facts', 0)}",
            sep=" | ",
        )

    if not records:
        raise RuntimeError("No supported XBRL facts extracted")

    if not totals["dimensional_facts"]:
        raise RuntimeError("No dimensional facts extracted")

    frame = pd.DataFrame(records)

    if frame["fact_id"].duplicated().any():
        raise ValueError("Duplicate fact identifiers")

    SEGMENT_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_parquet(
        SEGMENT_FACTS_PATH,
        index=False,
    )

    report = {
        "filings_processed": len(reports),
        "companies": sorted(frame["ticker"].unique()),
        "totals": dict(totals),
        "filings": reports,
    }

    SEGMENT_AUDIT_PATH.write_text(
        json.dumps(report, indent=2)
    )

    print("\nEXTRACTION SUMMARY")

    print(json.dumps(report["totals"], indent=2))

    print("\nFacts by company:")

    print(frame.groupby("ticker").size())

    print("\nSaved:", SEGMENT_FACTS_PATH)


if __name__ == "__main__":
    main()
