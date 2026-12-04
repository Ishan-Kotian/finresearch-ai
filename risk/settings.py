from pathlib import Path

from market.settings import MARKET_SUPPORTED_TICKERS


RISK_VERSION = "1.0.0"

RISK_POLICY_VERSION = "development-v1"

BASE_DIR = Path(__file__).resolve().parents[1]

RISK_OUTPUT_DIR = BASE_DIR / "data" / "risk_intelligence"

SUPPORTED_TICKERS = tuple(MARKET_SUPPORTED_TICKERS)

DEFAULT_CONFIDENCE_LEVEL = 0.95

DEFAULT_RISK_FREE_RATE = 0.0

MAX_COMPANIES = 5

MAX_EVIDENCE_ITEMS = 100

MAX_RISK_INDICATORS = 100

RISK_LIMITATIONS = (
    "Risk classifications are configurable research heuristics.",
    "Thresholds are not calibrated probabilities of default.",
    "Historical market risk does not predict future losses.",
    "Missing evidence must not be interpreted as low risk.",
    "Market observations are not independently verified "
    "point-in-time vendor snapshots.",
    "Qualitative disclosures may not describe realized events.",
    "Thresholds may require industry-specific calibration.",
)
