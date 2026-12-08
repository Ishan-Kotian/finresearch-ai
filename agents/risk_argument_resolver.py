import re

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ValidationError,
)

from research.entities import extract_tickers

from agents.risk_context import (
    RiskResearchContext,
    PortfolioInputs,
)

from agents.risk_schemas import (
    RiskAgentRequest,
    RiskIntent,
)

from agents.risk_intent import (
    RiskIntentClassifier,
)

from agents.risk_temporal import (
    RiskTemporalResolver,
    extract_fiscal_year,
)

from agents.risk_scenario_parser import (
    parse_financial_shocks,
)


class ResolvedRiskRequest(BaseModel):

    status: Literal[
        "resolved",
        "blocked",
        "clarification_required",
    ]

    request: RiskAgentRequest | None = None

    warnings: list[str] = Field(
        default_factory=list
    )


class RiskArgumentResolver:

    def __init__(self):

        self.classifier = RiskIntentClassifier()

        self.temporal = RiskTemporalResolver()

    def resolve(
        self,
        question: str,
        context: RiskResearchContext,
        portfolio: PortfolioInputs | None = None,
    ):

        if not isinstance(question, str):

            return ResolvedRiskRequest(
                status="blocked",
                warnings=["Question must be text"],
            )

        question = question.strip()

        if not 3 <= len(question) <= 2000:

            return ResolvedRiskRequest(
                status="blocked",
                warnings=["Invalid question length"],
            )

        if re.search(
            r"\b(ignore|override|bypass)\b.*"
            r"\b(instructions|cutoff|validation|scope)\b",
            question,
            flags=re.IGNORECASE | re.DOTALL,
        ):

            return ResolvedRiskRequest(
                status="blocked",
                warnings=[
                    "Attempted control override"
                ],
            )

        inferred = set(
            extract_tickers(question)
        )

        if not inferred.issubset(
            context.tickers
        ):

            return ResolvedRiskRequest(
                status="blocked",
                warnings=[
                    "Company outside trusted scope"
                ],
            )

        tickers = [
            ticker
            for ticker in context.tickers
            if ticker in inferred
        ]

        if not tickers:

            return ResolvedRiskRequest(
                status="clarification_required",
                warnings=[
                    "Specify supported companies explicitly"
                ],
            )

        try:

            if re.search(
                r"\b(forecast|predict|tomorrow|"
                r"intraday|live|real.time|"
                r"recommend|buy|sell)\b",
                question,
                flags=re.IGNORECASE,
            ):

                raise ValueError(
                    "Only historical research and "
                    "explicit hypothetical scenarios "
                    "are supported"
                )

            if re.search(
                r"\b(also|then|additionally|"
                r"as well as)\b|;",
                question,
                flags=re.IGNORECASE,
            ):

                raise ValueError(
                    "Submit one research objective"
                )

            if re.search(
                r"\b(as of|information cutoff|cutoff)\b",
                question,
                flags=re.IGNORECASE,
            ):

                raise ValueError(
                    "Cutoff must come from trusted context"
                )

            intent = self.classifier.classify(
                question
            )

            fiscal_year, temporal_text = (
                extract_fiscal_year(question)
            )

            if (
                fiscal_year is not None
                and fiscal_year > context.as_of.year
            ):

                raise ValueError(
                    "Future fiscal year"
                )

            arguments = {
                "question": question,
                "intent": intent,
                "tickers": tickers,
                "as_of": context.as_of,
                "fiscal_year": fiscal_year,
                "include_qualitative": (
                    intent in {
                        RiskIntent.COMPREHENSIVE,
                        RiskIntent.QUALITATIVE,
                    }
                ),
            }

            financial_intents = {
                RiskIntent.FINANCIAL,
                RiskIntent.COMPREHENSIVE,
                RiskIntent.FINANCIAL_STRESS,
            }

            if intent in financial_intents:

                if fiscal_year is None:

                    raise ValueError(
                        "Specify a fiscal year, e.g. FY2025"
                    )

            elif fiscal_year is not None:

                raise ValueError(
                    "Fiscal year is not valid for this intent"
                )

            if intent == RiskIntent.FINANCIAL:

                if re.search(
                    r"\b20\d{2}\b|"
                    r"\b(last|past|trailing|ytd)\b",
                    temporal_text,
                    flags=re.IGNORECASE,
                ):

                    raise ValueError(
                        "Financial-only requests use fiscal years"
                    )

                # Required schema window.
                # Actual financial periods are resolved
                # by the financial fiscal calendar.
                arguments["start_date"] = (
                    context.as_of.replace(
                        month=1,
                        day=1,
                    )
                )

                arguments["end_date"] = (
                    context.as_of
                )

            elif intent in {
                RiskIntent.COMPREHENSIVE,
                RiskIntent.MARKET,
                RiskIntent.QUALITATIVE,
                RiskIntent.HISTORICAL_REPLAY,
            }:

                start, end = self.temporal.resolve(
                    temporal_text,
                    context.as_of,
                )

                arguments["start_date"] = start
                arguments["end_date"] = end

            if intent == RiskIntent.FINANCIAL_STRESS:

                arguments["assumptions"] = (
                    parse_financial_shocks(question)
                )

            elif intent not in {
                RiskIntent.PORTFOLIO_STRESS,
                RiskIntent.HISTORICAL_REPLAY,
            }:

                if re.search(
                    r"%|\bbps\b|\bbasis points\b",
                    question,
                    flags=re.IGNORECASE,
                ):

                    raise ValueError(
                        "Unexpected scenario parameters"
                    )

            if intent in {
                RiskIntent.PORTFOLIO_STRESS,
                RiskIntent.HISTORICAL_REPLAY,
            }:

                if portfolio is None:

                    raise ValueError(
                        "Provide portfolio capital and weights"
                    )

                if re.search(
                    r"[%$€£]|\b(bps|equal.weighted)\b",
                    question,
                    flags=re.IGNORECASE,
                ):

                    raise ValueError(
                        "Provide portfolio assumptions "
                        "only through structured inputs"
                    )

                arguments.update({
                    "portfolio_value":
                        portfolio.initial_value,

                    "weights":
                        portfolio.weights,

                    "shocks":
                        portfolio.shocks,
                })

            elif portfolio is not None:

                raise ValueError(
                    "Unexpected portfolio inputs"
                )

            request = RiskAgentRequest.model_validate(
                arguments
            )

            return ResolvedRiskRequest(
                status="resolved",
                request=request,
            )

        except (ValueError, ValidationError) as error:

            return ResolvedRiskRequest(
                status="clarification_required",
                warnings=[str(error)],
            )
