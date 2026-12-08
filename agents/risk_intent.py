import re

from agents.risk_schemas import RiskIntent


class RiskIntentClassifier:

    PATTERNS = {
        RiskIntent.HISTORICAL_REPLAY:
            r"\b(historical replay|replay)\b",

        RiskIntent.PORTFOLIO_STRESS:
            r"\bportfolio stress(?: test)?\b",

        RiskIntent.FINANCIAL_STRESS:
            r"\b(stress test|financial stress)\b",

        RiskIntent.COMPREHENSIVE:
            r"\b(comprehensive|overall|all) risks?\b",

        RiskIntent.FINANCIAL:
            r"\bfinancial risks?\b",

        RiskIntent.MARKET:
            r"\b(market|volatility|tail) risks?\b",

        RiskIntent.QUALITATIVE:
            r"\b(business|qualitative|disclosed) risks?\b",
    }

    def classify(self, question):

        text = question.lower()

        matches = {
            intent
            for intent, pattern in self.PATTERNS.items()
            if re.search(pattern, text)
        }

        # Portfolio stress is a specialized stress test.
        if RiskIntent.PORTFOLIO_STRESS in matches:

            matches.discard(
                RiskIntent.FINANCIAL_STRESS
            )

        if len(matches) != 1:

            raise ValueError(
                "Specify exactly one supported risk objective"
            )

        return next(iter(matches))
