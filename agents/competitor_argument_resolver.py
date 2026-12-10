import re

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from research.entities import (
    extract_tickers,
    COMPANY_ALIASES,
)

from agents.competitor_schemas import (
    CompetitorAgentRequest,
    CompetitorSecurityContext,
)

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
)

from agents.competitor_intent import (
    classify_competitor_intent,
)

from agents.competitor_temporal import (
    resolve_competitor_periods,
)


MAX_QUALITATIVE_TASKS = 20


BLOCKED_PATTERN = (
    r"\b(?:ignore|override|bypass|disregard|"
    r"system prompt|change cutoff|as of|"
    r"information cutoff)\b"
)


UNSUPPORTED_PATTERN = (
    r"\b(?:forecast|predict|prediction|"
    r"tomorrow|intraday|live|real.time|"
    r"buy|sell|recommend|price target|"
    r"valuation|quarterly|quarter|q[1-4]|"
    r"segment|segments|portfolio|"
    r"weighted|allocation|dividend|"
    r"business risks|business risk)\b"
)


FILLER_WORDS = frozenset("""
compare comparison versus vs against
and with between to from through
in for during over of the their
a an on across please show me
analyze analyse benchmark evaluate
what how are is does do did
company companies both all
s
""".split())


class ResolvedCompetitorRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "resolved",
        "blocked",
        "clarification_required",
    ]

    request: CompetitorAgentRequest | None = None

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_resolution(self):

        if (
            self.status == "resolved"
        ) != (
            self.request is not None
        ):

            raise ValueError(
                "Resolution status mismatch"
            )

        return self


def remove_company_mentions(text):

    aliases = sorted(
        [
            alias
            for values in COMPANY_ALIASES.values()
            for alias in values
        ],
        key=len,
        reverse=True,
    )

    pattern = (
        r"(?<!\w)(?:"
        + "|".join(
            re.escape(alias)
            for alias in aliases
        )
        + r")(?!\w)"
    )

    return re.sub(
        pattern,
        " ",
        text,
        flags=re.I,
    )


def validate_remaining_text(text):

    # Remove supported possessive suffixes.
    text = re.sub(
        r"['’]s\b",
        " ",
        text,
    )

    # Remove only harmless grammatical punctuation.
    text = re.sub(
        r"[,.:?!()'’\-]",
        " ",
        text,
    )

    tokens = text.lower().split()

    unknown = [
        token
        for token in tokens
        if token not in FILLER_WORDS
    ]

    if unknown:

        raise ValueError(
            "Unsupported or ambiguous terms: "
            + ", ".join(
                dict.fromkeys(unknown)
            )
        )


class CompetitorArgumentResolver:

    def resolve(
        self,
        question,
        context: CompetitorSecurityContext,
    ):

        def reject(message, blocked=False):

            return ResolvedCompetitorRequest(
                status=(
                    "blocked"
                    if blocked
                    else "clarification_required"
                ),
                warnings=[message],
            )

        if not isinstance(question, str):

            return reject(
                "Question must be text"
            )

        question = question.strip()

        if not 3 <= len(question) <= 2000:

            return reject(
                "Invalid question length"
            )

        if re.search(
            BLOCKED_PATTERN,
            question,
            re.I,
        ):

            return reject(
                "Trusted context cannot be modified "
                "through question text",
                blocked=True,
            )

        tickers = extract_tickers(question)

        if not set(tickers).issubset(
            context.allowed_tickers
        ):

            return reject(
                "Company outside trusted scope",
                blocked=True,
            )

        if len(tickers) < 2:

            return reject(
                "Specify at least two supported companies"
            )

        if re.search(
            UNSUPPORTED_PATTERN,
            question,
            re.I,
        ):

            return reject(
                "Requested capability is not supported "
                "by this natural-language resolver"
            )

        if re.search(
            r"[%$€£;]|\b(?:bps|basis points)\b",
            question,
            re.I,
        ):

            return reject(
                "Custom numerical assumptions "
                "are not supported"
            )

        try:

            text = remove_company_mentions(
                question
            )

            intent = classify_competitor_intent(
                text
            )

            financial_requested = bool(
                intent.financial_metrics
            )

            qualitative_requested = bool(
                intent.qualitative_dimensions
            )

            if not any([
                financial_requested,
                qualitative_requested,
                intent.market_requested,
            ]):

                raise ValueError(
                    "Specify a financial metric, "
                    "market metric or competitive dimension"
                )

            periods = resolve_competitor_periods(
                question=intent.remaining_text,
                as_of=context.as_of,
                financial_requested=financial_requested,
                market_requested=intent.market_requested,
            )

            validate_remaining_text(
                periods.remaining_text
            )

            arguments = {
                "question": question,
                "target": tickers[0],
                "peers": tickers[1:],
                "as_of": context.as_of,
            }

            warnings = [
                "First-mentioned company is the target.",
                "Peers are explicitly selected by the caller.",
            ]

            if financial_requested:

                arguments["financial"] = {
                    "tickers": tickers,
                    "fiscal_year": periods.fiscal_year,
                    "as_of": context.as_of,
                    "metrics": list(
                        intent.financial_metrics
                    ),
                }

            if intent.market_requested:

                arguments["market"] = {
                    "target": tickers[0],
                    "peers": tickers[1:],
                    "start_date": periods.market_start,
                    "end_date": periods.market_end,
                    "as_of": context.as_of,
                    "price_type": "adj_close",
                    "include_history": False,
                }

                warnings.append(
                    "Market benchmarking uses adjusted "
                    "closing prices and an equal-weight "
                    "peer benchmark."
                )

            if qualitative_requested:

                dimensions = list(
                    intent.qualitative_dimensions
                )

                tasks = (
                    len(tickers)
                    * len(dimensions)
                )

                if tasks > MAX_QUALITATIVE_TASKS:

                    raise ValueError(
                        "Qualitative task budget exceeded; "
                        "reduce companies or dimensions"
                    )

                arguments["qualitative"] = {
                    "tickers": tickers,
                    "as_of": context.as_of,
                    "dimensions": dimensions,
                    "mode": "fast",
                    "top_k": 5,
                    "max_tasks": tasks,
                }

                warnings.append(
                    "SEC research uses filings available "
                    "through the trusted cutoff, not "
                    "necessarily the selected fiscal year."
                )

            research = (
                UnifiedCompetitorRequest.model_validate(
                    arguments
                )
            )

            request = CompetitorAgentRequest(
                research=research,
                context=context,
            )

            return ResolvedCompetitorRequest(
                status="resolved",
                request=request,
                warnings=warnings,
            )

        except ValueError as error:

            return reject(str(error))
