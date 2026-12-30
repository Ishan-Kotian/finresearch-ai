"""Financial checks shown when someone asks whether to buy a stock.

The demo has no share prices and knows nothing about the reader, so it
can't say buy or sell. It shows how each company did on five fixed tests
of its latest filed year. The limits are this project's own.
"""

import re

from agents.supervisor_planner import ADVICE, OVERRIDE, has
from demo.view import NAMES


MORE_ADVICE = (
    r"(?:good|best|better|top|worth|safe|right)\b.*"
    r"\b(?:buy|buying|investments?|invest(?:ing)? in|stocks?)|"
    r"stocks?\b.*\b(?:best|better)|"
    r"(?:suggest|recommend)\w*|buy"
)
NOTICE = (
    "This is not investment advice and not a recommendation to buy or sell. "
    "It uses past filings only. It leaves out the share price, whether the "
    "stock is expensive, and your own situation. Talk to a licensed adviser "
    "before you invest."
)


def asks_for_advice(question):
    if re.search(OVERRIDE, question, re.I | re.S):
        return False
    return has(ADVICE, question) or has(MORE_ADVICE, question)


def grade(value, strong, weak):
    """`strong` may be below `weak` when a low value is the good one."""
    if strong > weak:
        return (
            "strong" if value >= strong else "weak" if value < weak else "mixed"
        )
    return "strong" if value <= strong else "weak" if value > weak else "mixed"


def company_checks(ticker, rows, history):
    def figure(row):
        return next(
            (i for i in rows.get(row, []) if i["ticker"] == ticker), None
        )

    checks = []

    def add(name, status, text, rule, *figures):
        sources = [key for item in figures for key in item["sources"]]
        checks.append(
            {
                "name": name,
                "status": status,
                "text": text,
                "rule": rule,
                "sources": list(dict.fromkeys(sources)),
            }
        )

    growth = figure("revenue_growth")
    if growth:
        add(
            "Revenue growth",
            grade(growth["value"], 0.10, 0),
            growth["text"],
            "Strong at 10% or more, weak if revenue fell",
            growth,
        )

    margin = figure("operating_margin")
    if margin:
        add(
            "Operating margin",
            grade(margin["value"], 0.20, 0.10),
            margin["text"],
            "Strong at 20% or more, weak below 10%",
            margin,
        )
        ends = [year["end"] for year in history]
        place = ends.index(margin["end"]) if margin["end"] in ends else 0
        before = (
            history[place - 1]["values"].get("operating_margin")
            if place
            else None
        )
        if before:
            change = margin["value"] - before["value"]
            add(
                "Margin direction",
                grade(change, 0.01, -0.01),
                f"{change * 100:+.1f} points",
                "Change in operating margin. Strong if up 1 point or more, "
                "weak if down more than 1",
                margin,
            )

    cash = figure("free_cash_flow")
    if cash:
        add(
            "Free cash flow",
            "strong" if cash["value"] > 0 else "weak",
            cash["text"],
            "Strong if above zero",
            cash,
        )

    owed, assets = figure("total_liabilities"), figure("total_assets")
    if owed and assets and assets["value"] > 0:
        share = owed["value"] / assets["value"]
        add(
            "Liabilities",
            grade(share, 0.50, 0.75),
            f"{share:.1%} of assets",
            "Strong at 50% of assets or less, weak above 75%",
            owed,
            assets,
        )
    return checks


def describe(companies):
    def score(item):
        strong = sum(c["status"] == "strong" for c in item["checks"])
        return f"{strong} of {len(item['checks'])}"

    first, *rest = companies
    start = (
        f"{first['name']} was strong on {score(first)} financial checks"
    )
    if not rest:
        return start
    others = [f"{item['name']} on {score(item)}" for item in rest]
    return f"{start}, " + ", ".join(others)


def add_checks(result, question):
    """Turn a normal result into the answer to an advice question."""
    rows = {row["row"]: row["figures"] for row in result["rows"]}
    companies = [
        {
            "ticker": item["ticker"],
            "name": NAMES[item["ticker"]],
            "checks": company_checks(
                item["ticker"], rows, result["history"][item["ticker"]]
            ),
        }
        for item in result["companies"]
    ]
    companies = [item for item in companies if item["checks"]]
    result["question"] = question
    result["checks"] = companies
    result["notice"] = NOTICE
    if companies:
        result["headline"] = describe(companies)
    result["assumptions"] = [
        "Showed financial checks. This demo does not say buy or sell.",
        *result["assumptions"],
    ]
    return result
