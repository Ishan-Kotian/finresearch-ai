"""Compares report figures with answers taken from the filings. Uses no model."""

import csv
import math
from decimal import Decimal, InvalidOperation

from evaluation.report_eval.questions import (
    ANSWER,
    FIGURES,
    MILLIONS,
    PERCENT,
)


ANSWER_COLUMNS = (
    "id", "question", "company", "fiscal_year", "unit", "where_to_look",
    "filings", "your_answer", "filing_link",
)
CLAIM_COLUMNS = (
    "id", "company", "claim", "passage", "source", "source_url", "supported",
)

CORRECT, WRONG, MISSING, UNLABELED = (
    "correct", "wrong", "missing", "unlabeled",
)


def filings_page(ticker):
    from config.settings import COMPANIES

    return (
        "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
        f"&CIK={COMPANIES[ticker]}&type=10-K"
    )


def blank_answer_rows():
    return [
        {
            "id": f"{item.id}-{ticker}",
            "question": item.question,
            "company": ticker,
            "fiscal_year": item.fiscal_year,
            "unit": item.unit,
            "where_to_look": item.where,
            "filings": filings_page(ticker),
            "your_answer": "",
            "filing_link": "",
        }
        for item in FIGURES
        for ticker in item.tickers
    ]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    # utf-8-sig also reads files saved by Excel.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_answer(text):
    """'$1,234', '46.9%' and '(56)' all work. Blank means not labeled."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    cleaned = cleaned.strip("()")
    for character in "$,% ":
        cleaned = cleaned.replace(character, "")
    try:
        value = Decimal(cleaned)
    except InvalidOperation as error:
        raise ValueError(f"Not a number: {text!r}") from error
    if not value.is_finite():
        raise ValueError(f"Not a number: {text!r}")
    return -value if negative else value


def in_unit(value, unit):
    """Convert a report value to the unit used in the answer sheet."""
    if unit == MILLIONS:
        return value / Decimal(1_000_000)
    if unit == PERCENT:
        return value * 100
    return value


def matches(actual, expected, unit):
    if unit == MILLIONS:
        # Filings round to the million.
        return abs(actual - expected) <= max(
            Decimal(1), abs(expected) * Decimal("0.0005")
        )
    # A tenth of a point, or half a cent.
    limit = Decimal("0.1") if unit == PERCENT else Decimal("0.005")
    return abs(actual - expected) <= limit


def find_figure(response, ticker, row, fiscal_year):
    """The published figure for one company, or None."""
    for finding in response.findings:
        if (
            finding.ticker == ticker
            and finding.row == row
            and finding.value is not None
            and finding.period_end is not None
            and finding.period_end.year == fiscal_year
        ):
            return finding
    return None


def score_figures(responses, answers):
    by_id = {row["id"]: row for row in answers}
    results = []
    for item in FIGURES:
        for ticker in item.tickers:
            key = f"{item.id}-{ticker}"
            row = by_id.get(key, {})
            try:
                expected = parse_answer(row.get("your_answer"))
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error

            finding = find_figure(
                responses[item.id], ticker, item.row, item.fiscal_year
            )
            actual = in_unit(finding.value, item.unit) if finding else None
            if expected is None:
                outcome = UNLABELED
            elif actual is None:
                outcome = MISSING
            elif matches(actual, expected, item.unit):
                outcome = CORRECT
            else:
                outcome = WRONG
            results.append(
                {
                    "id": key,
                    "question": item.question,
                    "company": ticker,
                    "unit": item.unit,
                    "expected": expected,
                    # Not shown before you answer, so it can't sway you.
                    "actual": None if outcome == UNLABELED else actual,
                    "outcome": outcome,
                }
            )
    return results


def behaved(item, response):
    if item.expected != ANSWER:
        return response.status.value == item.expected and not response.findings
    ends = {
        finding.period_end.year
        for finding in response.findings
        if finding.period_end is not None
    }
    return ends == {item.fiscal_year} and all(
        source.available_date <= item.as_of for source in response.evidence
    )


def score_claims(rows):
    """Count yes and no judgments. Blank rows are not counted."""
    yes = no = 0
    for row in rows:
        answer = (row["supported"] or "").strip().lower()
        if answer in {"yes", "y"}:
            yes += 1
        elif answer in {"no", "n"}:
            no += 1
        elif answer:
            raise ValueError(
                f"{row['id']}: write yes or no, not {row['supported']!r}"
            )
    return yes, no, len(rows) - yes - no


def interval(successes, total):
    """95% Wilson interval. Small samples give wide intervals."""
    if not total:
        return None
    z = 1.96
    share = successes / total
    center = share + z * z / (2 * total)
    spread = z * math.sqrt(
        share * (1 - share) / total + z * z / (4 * total * total)
    )
    scale = 1 + z * z / total
    return max(0.0, (center - spread) / scale), min(
        1.0, (center + spread) / scale
    )


def describe_share(successes, total):
    if not total:
        return "not scored yet"
    low, high = interval(successes, total)
    return (
        f"{successes} of {total} ({successes / total:.0%}, "
        f"95% interval {low:.0%} to {high:.0%})"
    )
