from pathlib import Path

from market.settings import MARKET_SUPPORTED_TICKERS


BASE_DIR = Path(__file__).resolve().parents[1]

COMPETITOR_VERSION = "1.0.0"

PEER_REGISTRY_VERSION = "development-v1"

COMPETITOR_OUTPUT_DIR = (
    BASE_DIR / "data" / "competitor_intelligence"
)

SUPPORTED_TICKERS = tuple(
    MARKET_SUPPORTED_TICKERS
)

MAX_COMPANIES = 5

MAX_METRICS = 15

MAX_FISCAL_YEAR_END_GAP_DAYS = 100

COMPETITOR_LIMITATIONS = (
    "Peer relationships are manually curated.",
    "The supported universe is not exhaustive.",
    "Competitive overlap is not market share.",
    "Consolidated financial metrics may include different businesses.",
    "Fiscal years may have different reporting boundaries.",
    "Missing evidence must not be treated as zero.",
    "Peer rankings are metric-specific research outputs.",
    "Historical performance does not predict future performance.",
)
