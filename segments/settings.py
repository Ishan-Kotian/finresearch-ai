from config.settings import (
    DATA_DIR,
    STAGING_DIR,
    COMPANIES,
)

SEGMENT_VERSION = "1.0.0"

SEGMENT_OUTPUT_DIR = (
    DATA_DIR / "segment_intelligence"
)

SEGMENT_FACTS_PATH = (
    SEGMENT_OUTPUT_DIR / "dimensional_facts.parquet"
)

SEGMENT_AUDIT_PATH = (
    SEGMENT_OUTPUT_DIR / "extraction_audit.json"
)

FILING_INDEX_PATH = (
    STAGING_DIR / "filing_index.parquet"
)

SUPPORTED_TICKERS = tuple(COMPANIES)

SUPPORTED_FORMS = {"10-K", "10-Q"}

METRIC_CONCEPTS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax":
        "revenue",
    "Revenues": "revenue",
    "SalesRevenueNet": "revenue",
    "OperatingIncomeLoss": "operating_income",
    "SegmentProfitLoss": "segment_profit_loss",
    "GrossProfit": "gross_profit",
    "Assets": "assets",
}

SEGMENT_LIMITATIONS = [
    "Segment definitions can change between filings.",
    "Different dimensional axes must not be combined.",
    "Segment profit is not necessarily operating income.",
    "Missing facts must not be treated as zero.",
    "Extraction supports a restricted Inline XBRL subset.",
    "Filing dates are used as information cutoffs.",
    "Same-day filing availability is not time-of-day aware.",
    "Source hashes do not independently authenticate filings.",
    "Revenue reconciliation does not establish taxonomy completeness.",
]
