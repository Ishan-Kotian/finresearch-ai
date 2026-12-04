import re


METRIC_ALIASES = {

    "revenue": [
        "revenue",
        "revenues",
        "net sales",
        "total sales",
        "sales revenue",
        "turnover",
    ],

    "operating_income": [
        "operating income",
        "operating profit",
        "income from operations",
        "profit from operations",
        "operating loss",
    ],

    "net_income": [
        "net income",
        "net profit",
        "net earnings",
        "net loss",
    ],

    "gross_profit": [
        "gross profit",
    ],

    "gross_margin": [
        "gross margin",
        "gross profit margin",
    ],

    "operating_margin": [
        "operating margin",
        "operating profit margin",
    ],

    "net_margin": [
        "net margin",
        "net profit margin",
    ],

    "operating_cash_flow": [
        "operating cash flow",
        "cash flow from operations",
        "cash from operating activities",
        "cash provided by operating activities",
        "cash generated from operations",
    ],

    "free_cash_flow": [
        "free cash flow",
        "fcf",
    ],

    "capital_expenditure": [
        "capital expenditure",
        "capital expenditures",
        "capital spending",
        "capex",
    ],

    "earnings_per_share": [
        "earnings per share",
        "eps",
    ],

    "ebitda": [
        "ebitda",
        "earnings before interest taxes depreciation and amortization",
    ],

    "total_assets": [
        "total assets",
    ],

    "total_liabilities": [
        "total liabilities",
    ],

    "research_and_development": [
        "research and development",
        "r&d",
    ],

    "cost_of_revenue": [
        "cost of revenue",
        "cost of revenues",
        "cost of sales",
        "cost of goods sold",
        "cogs",
    ],
}


PATTERNS = sorted(
    [
        (
            metric,
            re.compile(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                re.IGNORECASE,
            ),
        )
        for metric, aliases in METRIC_ALIASES.items()
        for alias in aliases
    ],
    key=lambda item: len(item[1].pattern),
    reverse=True,
)


def extract_financial_metrics(text):

    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    metrics = set()
    occupied = []

    for metric, pattern in PATTERNS:

        for match in pattern.finditer(text):

            start, end = match.span()

            if any(
                start < old_end and end > old_start
                for old_start, old_end in occupied
            ):
                continue

            metrics.add(metric)
            occupied.append((start, end))

    return metrics


def check_metric_alignment(claim, evidence):

    claim_metrics = extract_financial_metrics(claim)

    evidence_metrics = extract_financial_metrics(
        evidence
    )

    missing_metrics = (
        claim_metrics - evidence_metrics
    )

    return {
        "aligned": not missing_metrics,
        "claim_metrics": sorted(claim_metrics),
        "evidence_metrics": sorted(evidence_metrics),
        "missing_metrics": sorted(missing_metrics),
        "applicable": bool(claim_metrics),
    }
