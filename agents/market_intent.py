import re

from enum import Enum

from pydantic import BaseModel, Field


class MarketIntent(str, Enum):

    HISTORY = "history"
    PERFORMANCE = "performance"
    TECHNICAL = "technical"
    COMPARISON = "comparison"
    CORRELATION = "correlation"
    PORTFOLIO = "portfolio"
    RELATIVE = "relative"
    UNKNOWN = "unknown"


INTENT_TO_TOOL = {
    MarketIntent.HISTORY:
        "get_market_history",

    MarketIntent.PERFORMANCE:
        "calculate_market_performance",

    MarketIntent.TECHNICAL:
        "get_technical_indicators",

    MarketIntent.COMPARISON:
        "compare_market_performance",

    MarketIntent.CORRELATION:
        "calculate_correlation_matrix",

    MarketIntent.PORTFOLIO:
        "analyze_portfolio_risk",

    MarketIntent.RELATIVE:
        "calculate_relative_performance",
}


class MarketIntentResult(BaseModel):

    intent: MarketIntent

    selected_tools: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class MarketIntentRouter:

    def route(self, question):

        text = question.lower()

        patterns = {

            MarketIntent.RELATIVE: (
                r"\b(beta|tracking error|information ratio|"
                r"relative performance|relative return)\b"
            ),

            MarketIntent.CORRELATION: (
                r"\b(correlation|correlations|covariance)\b"
            ),

            MarketIntent.PORTFOLIO: (
                r"\b(portfolio|diversification|"
                r"risk attribution|risk contribution)\b"
            ),

            MarketIntent.TECHNICAL: (
                r"\b(rsi|macd|sma|ema|atr|obv|bollinger|"
                r"moving average|technical indicators?|"
                r"rate of change)\b"
            ),

            MarketIntent.COMPARISON: (
                r"\b(compare|comparison|versus|vs|"
                r"outperform|outperformed)\b"
            ),

            MarketIntent.PERFORMANCE: (
                r"\b(return|returns|performance|volatility|"
                r"sharpe|sortino|drawdown|cagr|"
                r"value at risk|var|expected shortfall)\b"
            ),

            MarketIntent.HISTORY: (
                r"\b(price|prices|ohlcv|volume|"
                r"market history|historical data)\b"
            ),
        }

        matches = [
            intent
            for intent, pattern in patterns.items()
            if re.search(pattern, text)
        ]

        if not matches:

            return MarketIntentResult(
                intent=MarketIntent.UNKNOWN,
                warnings=["Unsupported market intent"],
            )

        specialized = [
            intent for intent in matches
            if intent not in {
                MarketIntent.PERFORMANCE,
                MarketIntent.HISTORY,
                MarketIntent.COMPARISON,
            }
        ]

        if len(specialized) > 1:

            return MarketIntentResult(
                intent=MarketIntent.UNKNOWN,
                warnings=["Multiple specialized intents"],
            )

        if re.search(
            r"\b(also|then|additionally|as well as)\b|;",
            text,
        ):

            return MarketIntentResult(
                intent=MarketIntent.UNKNOWN,
                warnings=["Compound requests are unsupported"],
            )

        intent = matches[0]

        return MarketIntentResult(
            intent=intent,
            selected_tools=[INTENT_TO_TOOL[intent]],
        )
