import re

from typing import Any

from pydantic import BaseModel, Field

from research.entities import extract_tickers

from agents.market_intent import (
    MarketIntentRouter,
)

from agents.market_temporal import (
    MarketTemporalResolver,
)

from market.tools.serialization import normalize_json


class ResolvedMarketCall(BaseModel):

    resolved: bool = False

    tool_name: str | None = None

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class MarketArgumentResolver:

    def __init__(self, registry):

        self.registry = registry

        self.router = MarketIntentRouter()

        self.temporal = MarketTemporalResolver()

    def resolve(self, question, context):

        def unresolved(message):

            return ResolvedMarketCall(
                warnings=[message],
            )

        plan = self.router.route(question)

        if len(plan.selected_tools) != 1:

            return ResolvedMarketCall(
                warnings=plan.warnings,
            )

        tool = plan.selected_tools[0]

        definition = self.registry.tools.get(tool)

        if definition is None:

            return unresolved(
                "Market tool is unavailable"
            )

        inferred = list(
            dict.fromkeys(
                extract_tickers(question)
            )
        )

        authorized = set(context.tickers)

        if inferred and not set(inferred).issubset(
            authorized
        ):

            return unresolved(
                "Question contains unauthorized companies"
            )

        tickers = inferred or list(context.tickers)

        fields = definition.input_schema.model_fields

        try:

            period = self.temporal.resolve(
                question,
                context.as_of,
            )

            arguments = {
                "start_date":
                    period.start_date.isoformat(),

                "end_date":
                    period.end_date.isoformat(),

                "as_of":
                    context.as_of.isoformat(),

                "price_type":
                    "adj_close",
            }

            if "ticker" in fields:

                if len(tickers) != 1:

                    raise ValueError(
                        "Single-company tool requires one ticker"
                    )

                arguments["ticker"] = tickers[0]

            elif "tickers" in fields:

                if not 2 <= len(tickers) <= 5:

                    raise ValueError(
                        "Comparison requires 2–5 companies"
                    )

                arguments["tickers"] = tickers

            if tool == "calculate_relative_performance":

                benchmark_match = re.search(
                    r"\b(?:against|benchmark(?:ed)?"
                    r"(?:\s+against)?|relative\s+to)"
                    r"\s+(.+)",
                    question,
                    flags=re.IGNORECASE,
                )

                if not benchmark_match:

                    raise ValueError(
                        "Explicit benchmark is required"
                    )

                candidates = extract_tickers(
                    benchmark_match.group(1)
                )

                if len(candidates) != 1:

                    raise ValueError(
                        "Ambiguous benchmark"
                    )

                benchmark = candidates[0]

                if benchmark not in tickers:

                    raise ValueError(
                        "Benchmark outside requested universe"
                    )

                arguments["benchmark_ticker"] = benchmark

            text = question.lower()

            if re.search(
                r"\b(unadjusted|raw close)\b",
                text,
            ):

                arguments["price_type"] = "close"

            if re.search(
                r"\b(weights?|weighted|allocation|"
                r"risk.free|confidence level)\b|%",
                text,
            ):

                raise ValueError(
                    "Custom numerical parameters require "
                    "structured input"
                )

            if re.search(
                r"\b(forecast|predict|tomorrow|"
                r"intraday|live|real.time)\b",
                text,
            ):

                raise ValueError(
                    "Only historical daily analytics "
                    "are supported"
                )

            if re.search(
                r"\b(fiscal|fy\d{2,4}|q[1-4]|"
                r"quarter|quarterly)\b",
                text,
            ):

                raise ValueError(
                    "Use explicit calendar date ranges"
                )

            if re.search(
                r"\b(as of|information cutoff)\b",
                text,
            ):

                raise ValueError(
                    "Set information cutoff through "
                    "the trusted request context"
                )

            validated = (
                definition.input_schema
                .model_validate(arguments)
            )

            return ResolvedMarketCall(

                resolved=True,

                tool_name=tool,

                arguments=normalize_json(
                    validated.model_dump(
                        mode="python"
                    )
                ),
            )

        except Exception as exc:

            return unresolved(str(exc))
