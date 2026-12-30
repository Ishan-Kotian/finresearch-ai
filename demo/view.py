"""Turns a finished research response into plain data for the demo page."""

from agents.argument_resolver import extract_metrics
from agents.supervisor_adapters import format_amount, metric_label, normalize
from agents.supervisor_report import safe_url
from financial.calculations import to_decimal
from financial.fiscal_calendar import FinancialFiscalCalendar
from financial.point_in_time_schemas import FactStatus, FinancialFactRequest


NAMES = {
    "AAPL": "Apple",
    "AMD": "AMD",
    "GOOGL": "Alphabet",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
}
HISTORY_YEARS = 5
HISTORY_INPUTS = (
    "revenue",
    "net_income",
    "gross_profit",
    "operating_income",
    "operating_cash_flow",
    "capital_expenditure",
)


def possessive(name):
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def order_rows(rows, question):
    """Measures the question names come first, as in the full report."""
    asked = extract_metrics(question)
    growth = any(word in question.lower() for word in ("growth", "grow", "grew"))

    def rank(row):
        base = row.removesuffix("_growth")
        if row not in asked and base not in asked:
            return 2
        return 0 if (row != base) == growth else 1

    return sorted(rows, key=rank)


def headline(figures, label):
    """One sentence built from checked figures. No model writes it."""
    if len(figures) == 1:
        item = figures[0]
        return (
            f"{possessive(NAMES[item['ticker']])} {label} was {item['text']}"
        )
    ranked = sorted(figures, key=lambda item: item["value"], reverse=True)
    first, last = ranked[0], ranked[-1]
    if first["text"] == last["text"]:
        return f"Both had the same {label}: {first['text']}" if len(
            ranked
        ) == 2 else f"All had the same {label}: {first['text']}"
    word = "higher" if len(ranked) == 2 else "highest"
    link = "against" if len(ranked) == 2 else "and the lowest was"
    return (
        f"{NAMES[first['ticker']]} had the {word} {label}: {first['text']}, "
        f"{link} {last['text']} at {NAMES[last['ticker']]}"
    )


def build_view(response):
    sources = {item.evidence_id: item for item in response.evidence}
    table, notes = {}, []
    for item in response.findings:
        if not item.row or item.value is None:
            notes.append(item.statement)
            continue
        text, _, note = (item.cell or "").partition(" (")
        table.setdefault(item.row, []).append(
            {
                "ticker": item.ticker,
                "value": float(item.value),
                "text": text,
                "note": note.rstrip(")"),
                "end": str(item.period_end) if item.period_end else None,
                "sources": item.evidence_ids,
            }
        )
    rows = [
        {
            "row": row,
            "label": metric_label(row)[:1].upper() + metric_label(row)[1:],
            "figures": table[row],
        }
        for row in order_rows(table, response.request.question)
    ]
    return {
        "question": response.request.question,
        "as_of": str(response.request.as_of),
        "companies": [
            {"ticker": ticker, "name": NAMES[ticker]}
            for ticker in response.request.tickers
        ],
        "headline": (
            headline(rows[0]["figures"], metric_label(rows[0]["row"]))
            if rows
            else notes[0]
        ),
        "rows": rows,
        "notes": notes,
        "assumptions": response.plan.assumptions,
        "warnings": response.plan.warnings,
        "sources": [
            {
                "id": key,
                "label": item.label,
                "url": safe_url(item.url),
            }
            for key, item in sources.items()
        ],
        "run": {
            "tasks": [task.question for task in response.plan.tasks],
            "kept": len(response.findings),
            "rejected": len(response.rejected),
            "seconds": round(response.total_latency_ms / 1000, 2),
        },
    }


def build_history(store, ticker, as_of):
    """Up to five fiscal years, using only facts filed by the cutoff."""
    facts = store.facts
    known = facts[(facts["ticker"] == ticker) & (facts["filed_date"] <= as_of)]
    boundaries = FinancialFiscalCalendar(known).boundaries.get(ticker, [])

    def fact(metric, year):
        result = store.retrieve(
            FinancialFactRequest(
                ticker=ticker,
                metric=metric,
                start_date=year.start_date,
                end_date=year.end_date,
                as_of=as_of,
            )
        )
        if result.status != FactStatus.FOUND:
            return None
        return to_decimal(result.selected.value)

    history = []
    for year in boundaries[-HISTORY_YEARS:]:
        found = {metric: fact(metric, year) for metric in HISTORY_INPUTS}
        revenue = found["revenue"]

        def share(metric):
            value = found[metric]
            return value / revenue if revenue and value is not None else None

        cash, capex = found["operating_cash_flow"], found["capital_expenditure"]
        values = {
            "revenue": (revenue, "USD"),
            "net_income": (found["net_income"], "USD"),
            "free_cash_flow": (
                None if cash is None or capex is None else cash - capex,
                "USD",
            ),
            "gross_margin": (share("gross_profit"), "ratio"),
            "operating_margin": (share("operating_income"), "ratio"),
            "net_profit_margin": (share("net_income"), "ratio"),
        }
        history.append(
            {
                "year": year.fiscal_year,
                "end": str(year.end_date),
                "values": {
                    name: {
                        "value": float(value),
                        "text": format_amount(*normalize(value, unit)),
                    }
                    for name, (value, unit) in values.items()
                    if value is not None
                },
            }
        )
    return history
