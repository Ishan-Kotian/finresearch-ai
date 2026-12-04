from pathlib import Path


MARKET_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parents[1]

MARKET_DATA_PATH = (
    BASE_DIR
    / "data"
    / "staging"
    / "market_prices.parquet"
)

MARKET_OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "market_intelligence"
)

MARKET_VALIDATED_PATH = (
    MARKET_OUTPUT_DIR
    / "validated_market_prices.parquet"
)

MARKET_AUDIT_PATH = (
    MARKET_OUTPUT_DIR
    / "market_data_audit.json"
)

MARKET_SUPPORTED_TICKERS = (
    "NVDA",
    "MSFT",
    "AAPL",
    "GOOGL",
    "AMD",
)

MARKET_REQUIRED_COLUMNS = (
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "ingested_at",
)

TRADING_DAYS_PER_YEAR = 252

DEFAULT_RISK_FREE_RATE = 0.0

SUPPORTED_PRICE_COLUMNS = (
    "close",
    "adj_close",
)

MARKET_DATA_LIMITATIONS = [

    "Historical daily market data only.",

    "Adjusted prices may incorporate retrospective "
    "corporate-action adjustments.",

    "Historical observations are not independently "
    "verified point-in-time vendor snapshots.",

    "Information cutoff restricts observation dates, "
    "not historical vendor availability.",

    "Market data may be delayed or incomplete.",
]
