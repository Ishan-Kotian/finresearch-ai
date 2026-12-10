import re

from dataclasses import dataclass

from competitor.metric_registry import COMPETITOR_METRICS

from competitor.qualitative_taxonomy import (
    CompetitiveDimension,
)


FINANCIAL_ALIASES = {
    "revenue": (
        "revenue", "sales", "total revenue",
    ),
    "operating_income": (
        "operating income", "operating profit",
    ),
    "net_income": (
        "net income", "net earnings", "net profit",
    ),
    "gross_margin": (
        "gross margin", "gross profit margin",
    ),
    "operating_margin": (
        "operating margin", "operating profit margin",
    ),
    "net_profit_margin": (
        "net margin", "net profit margin",
    ),
    "revenue_growth": (
        "revenue growth", "sales growth",
    ),
    "net_income_growth": (
        "net income growth", "earnings growth",
    ),
    "rd_intensity": (
        "r&d intensity", "research intensity",
    ),
    "operating_cash_flow_margin": (
        "operating cash flow margin",
    ),
    "free_cash_flow": (
        "free cash flow", "fcf",
    ),
    "free_cash_flow_margin": (
        "free cash flow margin", "fcf margin",
    ),
    "liabilities_to_assets": (
        "liabilities to assets",
        "liabilities-to-assets",
    ),
    "cash_to_assets": (
        "cash to assets", "cash-to-assets",
    ),
    "return_on_assets": (
        "return on assets",
        "return on average assets",
        "roa",
    ),
}


QUALITATIVE_ALIASES = {
    "competitive_advantages": (
        "competitive advantage",
        "competitive advantages",
        "competitive strengths",
        "competitive moat",
    ),
    "product_differentiation": (
        "product differentiation",
        "product differences",
    ),
    "competitor_mentions": (
        "competitor mentions",
        "named competitors",
    ),
    "business_strategy": (
        "business strategy",
        "business strategies",
    ),
    "growth_opportunities": (
        "growth opportunities",
        "market opportunities",
    ),
    "competitive_threats": (
        "competitive threats",
        "competitive risks",
    ),
    "barriers_to_entry": (
        "barriers to entry",
        "entry barriers",
    ),
    "ecosystem_strength": (
        "ecosystem strength",
        "ecosystem strengths",
    ),
    "innovation_strategy": (
        "innovation strategy",
        "innovation strategies",
    ),
    "business_weaknesses": (
        "business weaknesses",
        "competitive weaknesses",
    ),
}


MARKET_ALIASES = (
    "stock returns",
    "stock return",
    "stock performance",
    "market performance",
    "market returns",
    "annualized volatility",
    "volatility",
    "maximum drawdown",
    "max drawdown",
    "sharpe ratio",
    "relative return",
    "relative performance",
)


PROFITABILITY_METRICS = (
    "gross_margin",
    "operating_margin",
    "net_profit_margin",
)


SWOT_DIMENSIONS = (
    "competitive_advantages",
    "business_weaknesses",
    "growth_opportunities",
    "competitive_threats",
)


@dataclass(frozen=True)
class CompetitorIntent:

    financial_metrics: tuple[str, ...]

    qualitative_dimensions: tuple[str, ...]

    market_requested: bool

    remaining_text: str


def extract_phrases(text, aliases):

    candidates = sorted(
        [
            (phrase, name)
            for name, phrases in aliases.items()
            for phrase in phrases
        ],
        key=lambda item: len(item[0]),
        reverse=True,
    )

    found = []

    for phrase, name in candidates:

        pattern = (
            r"(?<!\w)"
            + re.escape(phrase)
            + r"(?!\w)"
        )

        if re.search(pattern, text, re.I):

            found.append(name)

            text = re.sub(
                pattern,
                " ",
                text,
                flags=re.I,
            )

    return tuple(dict.fromkeys(found)), text


def classify_competitor_intent(question):

    text = question.lower()

    metrics, text = extract_phrases(
        text,
        FINANCIAL_ALIASES,
    )

    dimensions, text = extract_phrases(
        text,
        QUALITATIVE_ALIASES,
    )

    market, text = extract_phrases(
        text,
        {"market": MARKET_ALIASES},
    )

    if re.search(r"\bprofitability\b", text):

        metrics = tuple(dict.fromkeys(
            (*metrics, *PROFITABILITY_METRICS)
        ))

        text = re.sub(
            r"\bprofitability\b",
            " ",
            text,
        )

    if re.search(r"\bswot\b", text):

        dimensions = tuple(dict.fromkeys(
            (*dimensions, *SWOT_DIMENSIONS)
        ))

        text = re.sub(
            r"\bswot\b",
            " ",
            text,
        )

    if not set(metrics).issubset(
        COMPETITOR_METRICS
    ):

        raise ValueError("Unknown financial metric")

    valid_dimensions = {
        item.value
        for item in CompetitiveDimension
    }

    if not set(dimensions).issubset(
        valid_dimensions
    ):

        raise ValueError("Unknown competitive dimension")

    return CompetitorIntent(
        financial_metrics=metrics,
        qualitative_dimensions=dimensions,
        market_requested=bool(market),
        remaining_text=text,
    )
