from risk.taxonomy import RiskCategory


MARKET_RISK_CATEGORIES = frozenset({
    RiskCategory.MARKET,
    RiskCategory.TAIL_RISK,
})

MARKET_RISK_CONFIDENCE_LEVEL = 0.95

MARKET_RISK_PRICE_TYPE = "adj_close"

MIN_VOLATILITY_RETURNS = 20

MIN_DRAWDOWN_RETURNS = 20

MIN_TAIL_RISK_RETURNS = 100

EXCHANGE_CALENDAR = "NASDAQ"

MARKET_RISK_LIMITATIONS = (
    "Risk estimates describe historical observations.",
    "Daily returns require consecutive exchange sessions.",
    "Annualized volatility assumes 252 trading sessions.",
    "Tail risk uses a 95 percent confidence level.",
    "Adjusted prices may contain retrospective adjustments.",
    "Dataset hashes identify local data, not vendor authenticity.",
    "Observation cutoffs do not establish historical data availability.",
    "Maximum drawdown is measured within the requested window.",
)
