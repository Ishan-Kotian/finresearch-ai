import json
import logging

import pandas as pd

from config.settings import (
    SEC_DIR,
    MARKET_DIR,
    FILINGS_DIR,
    STAGING_DIR,
    COMPANIES,
    START_DATE,
)

from financial.metric_registry import CALCULATED_GROSS_PROFIT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# Map XBRL concepts to standardized financial metrics
METRIC_MAP = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenue",
    "SalesRevenueNet": "revenue",
    "NetIncomeLoss": "net_income",
    "GrossProfit": "gross_profit",
    "OperatingIncomeLoss": "operating_income",
    "Assets": "total_assets",
    "Liabilities": "total_liabilities",
    "StockholdersEquity": "shareholders_equity",
    "NetCashProvidedByUsedInOperatingActivities": "operating_cash_flow",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capital_expenditure",
    # NVIDIA's cash flow statement combines property and intangible assets.
    "PaymentsToAcquireProductiveAssets": "capital_expenditure",
    "EarningsPerShareDiluted": "eps_diluted",
    "ResearchAndDevelopmentExpense": "rd_expense",
    "CashAndCashEquivalentsAtCarryingValue": "cash_equivalents",
}

FACT_COLUMNS = [
    "ticker",
    "cik",
    "metric",
    "xbrl_concept",
    "value",
    "unit",
    "start_date",
    "end_date",
    "filed_date",
    "fiscal_year",
    "fiscal_period",
    "form",
    "accession",
    "frame",
    "source_url",
]


# Used only for periods where the company did not report the preferred tag,
# so one filing never supplies two values for the same metric.
FALLBACK_CONCEPTS = {
    "PaymentsToAcquireProductiveAssets":
        "PaymentsToAcquirePropertyPlantAndEquipment",
    CALCULATED_GROSS_PROFIT: "GrossProfit",
}

# "Revenues" is the income statement total. The other tag can leave out
# items such as Alphabet's hedging gains.
REVENUE_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
)


def drop_covered_fallbacks(facts):
    """Remove fallback facts for periods the preferred concept covers."""

    for fallback, preferred in FALLBACK_CONCEPTS.items():

        periods = ["start_date", "end_date"]

        covered = set(
            facts.loc[
                facts["xbrl_concept"] == preferred, periods
            ].itertuples(index=False, name=None)
        )

        in_covered_period = pd.Series(
            [
                period in covered
                for period in facts[periods].itertuples(index=False, name=None)
            ],
            index=facts.index,
            dtype=bool,
        )

        redundant = (
            facts["xbrl_concept"] == fallback
        ) & in_covered_period

        facts = facts[~redundant]

    return facts.reset_index(drop=True)


def calculated_gross_profit(us_gaap):
    """Revenue minus cost of revenue, from the same filing and period."""

    def observations(concept):

        return us_gaap.get(concept, {}).get("units", {}).get("USD", [])

    def key(item):

        return item.get("accn"), item.get("start"), item.get("end")

    revenue = {}

    for concept in REVENUE_CONCEPTS:
        for item in observations(concept):
            if item.get("val") is not None:
                revenue.setdefault(key(item), item["val"])

    return [
        {**item, "val": revenue[key(item)] - item["val"]}
        for item in observations("CostOfRevenue")
        if item.get("val") is not None and key(item) in revenue
    ]


def load_json(path):
    """Read a JSON file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def flatten_company_facts(ticker, cik, payload):
    """Transform nested SEC XBRL facts into rows."""

    facts = payload.get("facts", {}).get("us-gaap", {})

    facts = {
        **facts,
        CALCULATED_GROSS_PROFIT: {
            "units": {"USD": calculated_gross_profit(facts)}
        },
    }

    records = []

    for concept, metric in {
        **METRIC_MAP,
        CALCULATED_GROSS_PROFIT: "gross_profit",
    }.items():

        concept_data = facts.get(concept, {})
        units = concept_data.get("units", {})

        for unit, observations in units.items():

            expected_unit = (
                "USD/shares"
                if metric == "eps_diluted"
                else "USD"
            )

            if unit != expected_unit:
                continue

            for observation in observations:

                form = observation.get("form")

                if form not in {
                    "10-K", "10-Q", "10-K/A", "10-Q/A"
                }:
                    continue

                end_date = observation.get("end")

                if not end_date or end_date < START_DATE:
                    continue

                accession = observation.get("accn")

                source_url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{accession.replace('-', '')}/"
                    f"{accession}-index.html"
                    if accession else None
                )

                records.append({
                    "ticker": ticker,
                    "cik": cik,
                    "metric": metric,
                    "xbrl_concept": concept,
                    "value": observation.get("val"),
                    "unit": unit,
                    "start_date": observation.get("start"),
                    "end_date": end_date,
                    "filed_date": observation.get("filed"),
                    "fiscal_year": observation.get("fy"),
                    "fiscal_period": observation.get("fp"),
                    "form": form,
                    "accession": accession,
                    "frame": observation.get("frame"),
                    "source_url": source_url,
                })

    return drop_covered_fallbacks(
        pd.DataFrame(records, columns=FACT_COLUMNS)
    )


def prepare_financial_facts():
    """Create a consolidated financial facts dataset."""

    frames = []

    for ticker, cik in COMPANIES.items():

        path = SEC_DIR / f"{ticker}_facts.json"

        if not path.exists():
            raise FileNotFoundError(path)

        payload = load_json(path)

        df = flatten_company_facts(ticker, cik, payload)

        if df.empty:
            raise ValueError(
                f"No supported financial facts for {ticker}"
            )

        frames.append(df)

        logger.info(
            "%s: extracted %s financial facts",
            ticker,
            len(df),
        )

    financials = pd.concat(frames, ignore_index=True)

    for column in [
        "start_date",
        "end_date",
        "filed_date",
    ]:
        financials[column] = pd.to_datetime(
            financials[column],
            errors="coerce",
        )

    financials["value"] = pd.to_numeric(
        financials["value"],
        errors="coerce",
    )

    financials["fiscal_year"] = pd.to_numeric(
        financials["fiscal_year"],
        errors="coerce",
    ).astype("Int64")

    financials = financials.dropna(
        subset=["ticker", "metric", "value", "end_date"]
    )

    financials = financials.drop_duplicates()

    financials = financials.sort_values(
        ["ticker", "metric", "end_date", "filed_date"]
    ).reset_index(drop=True)

    output = STAGING_DIR / "financial_facts.parquet"

    financials.to_parquet(
    output,
    index=False,
    engine="pyarrow",
    coerce_timestamps="us",
    allow_truncated_timestamps=True,)

    logger.info(
        "Saved %s financial facts to %s",
        len(financials),
        output,
    )

    return financials


def prepare_market_prices():
    """Combine historical market prices."""

    frames = []

    required_columns = [
        "ticker",
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "ingested_at",
    ]

    for ticker in COMPANIES:

        path = MARKET_DIR / f"{ticker}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        missing = set(required_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{ticker}: missing columns {missing}"
            )

        frames.append(df[required_columns])

        logger.info(
            "%s: loaded %s market records",
            ticker,
            len(df),
        )

    market = pd.concat(frames, ignore_index=True)

    market["date"] = pd.to_datetime(
        market["date"],
        errors="coerce",
    )

    market["ingested_at"] = pd.to_datetime(
        market["ingested_at"],
        errors="coerce",
        utc=True,
    )

    numeric_columns = [
        "open", "high", "low",
        "close", "adj_close", "volume",
    ]

    for column in numeric_columns:
        market[column] = pd.to_numeric(
            market[column],
            errors="coerce",
        )

    market = market.dropna(
        subset=["ticker", "date"] + numeric_columns
    )

    market = market[
        (market["close"] > 0)
        & (market["adj_close"] > 0)
        & (market["open"] > 0)
        & (market["low"] > 0)
        & (market["high"] >= market["low"])
        & (market["volume"] >= 0)
    ]

    market = market.sort_values("ingested_at")

    market = market.drop_duplicates(
        subset=["ticker", "date"],
        keep="last",
    )

    market = market.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    output = STAGING_DIR / "market_prices.parquet"

    market.to_parquet(
    output,
    index=False,
    engine="pyarrow",
    coerce_timestamps="us",
    allow_truncated_timestamps=True,)

    logger.info(
        "Saved %s market records to %s",
        len(market),
        output,
    )

    return market


def prepare_filing_index():
    """Consolidate SEC document metadata."""

    records = []

    for ticker in COMPANIES:

        path = SEC_DIR / f"{ticker}_filing_index.json"

        if not path.exists():
            raise FileNotFoundError(path)

        filings = load_json(path)

        for filing in filings:

            document_path = FILINGS_DIR / filing["local_path"]

            if not document_path.is_file():
                raise FileNotFoundError(document_path)

            records.append(filing)

    if not records:
        raise ValueError("No SEC filings available")

    filings = pd.DataFrame(records)

    filings["filing_date"] = pd.to_datetime(
        filings["filing_date"],
        errors="coerce",
    )

    filings["report_date"] = pd.to_datetime(
        filings["report_date"],
        errors="coerce",
    )

    filings = filings.drop_duplicates(
        subset=["ticker", "accession"]
    )

    output = STAGING_DIR / "filing_index.parquet"

    filings.to_parquet(
    output,
    index=False,
    engine="pyarrow",
    coerce_timestamps="us",
    allow_truncated_timestamps=True,)

    logger.info(
        "Saved %s filing records to %s",
        len(filings),
        output,
    )

    return filings


def main():

    logger.info("Starting financial data transformation")

    financials = prepare_financial_facts()
    market = prepare_market_prices()
    filings = prepare_filing_index()

    logger.info("Transformation completed successfully")

    print("\nDATASET SUMMARY")
    print("-" * 45)

    print(f"Financial facts: {len(financials):,}")
    print(f"Market records:  {len(market):,}")
    print(f"SEC filings:     {len(filings):,}")

    print("\nFinancial metrics:")
    print(financials["metric"].value_counts())

    print("\nMarket records by company:")
    print(market.groupby("ticker").size())

    print("\nFilings by company:")
    print(filings.groupby("ticker").size())


if __name__ == "__main__":
    main()