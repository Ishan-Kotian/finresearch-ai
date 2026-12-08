import re

from decimal import Decimal

from risk.scenario_schemas import (
    ScenarioAssumptions,
)


def parse_financial_shocks(question):

    text = question.lower().replace("−", "-")

    revenue_pattern = (
        r"\brevenue\s+by\s+"
        r"([+-]\d+(?:\.\d+)?)\s*%"
    )

    margin_pattern = (
        r"\boperating\s+margin\s+by\s+"
        r"([+-]\d+)\s*(?:bps|basis points)\b"
    )

    revenue = re.findall(
        revenue_pattern,
        text,
    )

    margin = re.findall(
        margin_pattern,
        text,
    )

    if len(revenue) != 1 or len(margin) != 1:

        raise ValueError(
            "Specify signed revenue percentage "
            "and operating margin basis-point shocks"
        )

    remaining = re.sub(
        revenue_pattern,
        "",
        text,
    )

    remaining = re.sub(
        margin_pattern,
        "",
        remaining,
    )

    if re.search(
        r"%|\bbps\b|\bbasis points\b|"
        r"\b(liquidity|equity|assets|liabilities)\b",
        remaining,
    ):

        raise ValueError(
            "Additional scenario assumptions are unsupported"
        )

    return ScenarioAssumptions(
        name="custom",
        revenue_shock=(
            Decimal(revenue[0]) / Decimal("100")
        ),
        margin_shock_bps=int(margin[0]),
    )
