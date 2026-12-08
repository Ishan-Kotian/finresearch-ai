from risk.financial_specs import FINANCIAL_CATEGORIES

from risk.market_settings import MARKET_RISK_CATEGORIES

from risk.qualitative_settings import QUALITATIVE_CATEGORIES


UNIFIED_RISK_VERSION = "1.0.0"

DOMAIN_CATEGORIES = {
    "financial": frozenset(FINANCIAL_CATEGORIES),
    "market": frozenset(MARKET_RISK_CATEGORIES),
    "qualitative": frozenset(QUALITATIVE_CATEGORIES),
}

MAX_UNIFIED_EVIDENCE = 600

MAX_UNIFIED_INDICATORS = 100

MAX_UNIFIED_FINDINGS = 75

UNIFIED_LIMITATIONS = (
    "No composite risk score is calculated.",
    "Quantitative classifications use development thresholds.",
    "Financial fiscal periods differ from market analysis windows.",
    "Qualitative disclosure coverage is not severity coverage.",
    "Missing evidence does not imply low risk.",
    "Historical observations do not predict future losses.",
    "Automated SEC verification is not human verification.",
)
