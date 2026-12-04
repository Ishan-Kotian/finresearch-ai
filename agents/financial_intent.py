import re

from enum import Enum

from pydantic import BaseModel, Field


class FinancialIntent(str, Enum):

    COMPARISON = "comparison"

    ANNUAL_GROWTH = "annual_growth"

    QUARTERLY_GROWTH = "quarterly_growth"

    QUARTERLY_FINANCIALS = "quarterly_financials"

    ANNUAL_STATEMENT = "annual_statement"

    TTM = "ttm"

    RECONCILIATION = "reconciliation"

    EXACT_PERIOD = "exact_period"

    GENERAL = "general"


INTENT_TO_TOOLS = {

    FinancialIntent.COMPARISON:
        ["compare_companies"],

    FinancialIntent.ANNUAL_GROWTH:
        ["calculate_annual_growth"],

    FinancialIntent.QUARTERLY_GROWTH:
        ["calculate_quarterly_growth"],

    FinancialIntent.QUARTERLY_FINANCIALS:
        ["get_quarterly_financials"],

    FinancialIntent.ANNUAL_STATEMENT:
        ["get_financial_statement"],

    FinancialIntent.TTM:
        ["calculate_ttm"],

    FinancialIntent.RECONCILIATION:
        ["reconcile_financials"],

    FinancialIntent.EXACT_PERIOD:
        ["get_financial_metric"],
}


class FinancialIntentResult(BaseModel):

    question: str

    intents: list[FinancialIntent]

    selected_tools: list[str]

    fiscal_years: list[int] = Field(
        default_factory=list
    )

    quarters: list[int] = Field(
        default_factory=list
    )

    confidence: str

    warnings: list[str] = Field(
        default_factory=list
    )


class FinancialIntentRouter:

    def route(self, question):

        text = question.lower()

        fiscal_years = sorted({

            int(value)

            for value in re.findall(
                r"\bfy\s*[- ]?\s*(20\d{2})\b",
                text,
            )
        })

        quarters = sorted({

            int(value)

            for value in re.findall(
                r"\bq\s*([1-4])\b",
                text,
            )
        })

        explicit_dates = re.findall(
            r"\b\d{4}-\d{2}-\d{2}\b",
            text,
        )

        has_quarter = bool(
            quarters
            or re.search(
                r"\bquarter(?:ly|s)?\b",
                text,
            )
        )

        has_growth = bool(re.search(

            r"\b(?:growth|yoy|qoq|year.over.year|"
            r"quarter.over.quarter)\b",

            text,
        ))

        has_ttm = bool(re.search(

            r"\b(?:ttm|trailing twelve.months?|"
            r"trailing 12.months?)\b",

            text,
        ))

        has_reconciliation = bool(re.search(

            r"\b(?:reconcile|reconciliation)\b",

            text,
        ))

        has_comparison = bool(re.search(

            r"\b(?:compare|comparison|versus|vs)\b",

            text,
        ))

        has_statement = bool(re.search(

            r"\b(?:financial statements?|"
            r"income statements?|balance sheets?|"
            r"cash flow statements?)\b",

            text,
        ))

        intents = []

        warnings = []

        if has_reconciliation:

            intents.append(
                FinancialIntent.RECONCILIATION
            )

        if has_ttm:

            intents.append(
                FinancialIntent.TTM
            )

        if has_growth:

            if has_quarter:

                intents.append(
                    FinancialIntent.QUARTERLY_GROWTH
                )

            elif fiscal_years or "annual" in text:

                intents.append(
                    FinancialIntent.ANNUAL_GROWTH
                )

        if has_comparison:

            if not (
                has_quarter
                or has_growth
                or has_ttm
                or has_reconciliation
            ):

                intents.append(
                    FinancialIntent.COMPARISON
                )

            else:

                warnings.append(
                    "Complex comparison requires "
                    "broader tool access"
                )

        if has_statement:

            intents.append(
                FinancialIntent.ANNUAL_STATEMENT
            )

        if (

            has_quarter

            and not has_growth

            and not has_ttm

            and not has_reconciliation
        ):

            intents.append(
                FinancialIntent.QUARTERLY_FINANCIALS
            )

        if len(explicit_dates) == 2:

            intents.append(
                FinancialIntent.EXACT_PERIOD
            )

        intents = list(dict.fromkeys(intents))

        if not intents or warnings:

            return FinancialIntentResult(

                question=question,

                intents=[
                    FinancialIntent.GENERAL
                ],

                selected_tools=[],

                fiscal_years=fiscal_years,

                quarters=quarters,

                confidence="low",

                warnings=warnings,
            )

        tools = list(dict.fromkeys(

            tool

            for intent in intents

            for tool in INTENT_TO_TOOLS[intent]
        ))

        return FinancialIntentResult(

            question=question,

            intents=intents,

            selected_tools=tools,

            fiscal_years=fiscal_years,

            quarters=quarters,

            confidence=(
                "high"
                if len(intents) == 1
                else "medium"
            ),

            warnings=warnings,
        )
