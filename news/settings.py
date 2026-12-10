from pathlib import Path
from types import MappingProxyType


NEWS_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parents[1]

NEWS_DATA_DIR = BASE_DIR / "data" / "news_intelligence"

NEWS_BRONZE_DIR = NEWS_DATA_DIR / "bronze"

NEWS_SILVER_DIR = NEWS_DATA_DIR / "silver"

NEWS_GOLD_DIR = NEWS_DATA_DIR / "gold"

NEWS_RAW_PATH = NEWS_BRONZE_DIR / "sec_news.jsonl"

NEWS_AUDIT_PATH = NEWS_DATA_DIR / "news_audit.json"


COMPANY_CIKS = MappingProxyType({
    "NVDA": "0001045810",
    "MSFT": "0000789019",
    "AAPL": "0000320193",
    "GOOGL": "0001652044",
    "AMD": "0000002488",
})

SUPPORTED_TICKERS = tuple(COMPANY_CIKS)

SEC_SUBMISSIONS_URL = (
    "https://data.sec.gov/submissions/"
)

SEC_ARCHIVE_URL = (
    "https://www.sec.gov/Archives/edgar/data/"
)

SUPPORTED_SEC_FORMS = (
    "8-K",
    "8-K/A",
)

SEC_REQUEST_TIMEOUT = 30

SEC_REQUEST_INTERVAL = 0.25

MAX_ARTICLES_PER_COMPANY = 500

MAX_RESEARCH_ARTICLES = 100

MAX_TITLE_LENGTH = 1000

MAX_SUMMARY_LENGTH = 10000


NEWS_LIMITATIONS = [
    "News coverage is not exhaustive.",
    "SEC filings are corporate disclosures, not "
    "independent journalistic verification.",
    "Publication time and ingestion time are distinct.",
    "Historical backfills do not establish that "
    "records were locally available at the historical cutoff.",
    "Sentiment is not an investment recommendation.",
    "Market associations do not establish causation.",
    "Third-party content redistribution requires "
    "source-specific permission.",
    "Missing news does not establish the absence "
    "of a material event.",
]
