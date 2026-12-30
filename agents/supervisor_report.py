"""Renders a supervisor response as Markdown. Uses no model."""

import re

from agents.argument_resolver import extract_metrics
from agents.schemas import AgentName
from agents.supervisor_adapters import metric_label
from agents.supervisor_schemas import TaskStatus


SECTIONS = (
    (AgentName.FINANCIAL, "Company financials"),
    (AgentName.COMPETITOR, "Peer comparison"),
    (AgentName.MARKET, "Share price history"),
    (AgentName.RISK, "Risk indicators"),
    (AgentName.SEC_RESEARCH, "What the filings say"),
    (AgentName.NEWS, "Company news"),
)

AGENT_LABELS = {
    AgentName.FINANCIAL: "Financial analyst",
    AgentName.COMPETITOR: "Competitor analyst",
    AgentName.MARKET: "Market analyst",
    AgentName.RISK: "Risk analyst",
    AgentName.SEC_RESEARCH: "SEC researcher",
    AgentName.NEWS: "News analyst",
}

STATUS_LABELS = {
    TaskStatus.NO_EVIDENCE: "found no usable evidence",
    TaskStatus.UNAVAILABLE: "returned nothing usable",
    TaskStatus.BLOCKED: "was stopped by a safety check",
    TaskStatus.FAILED: "failed",
    TaskStatus.SKIPPED: "was skipped",
}


def escape(text):
    """Stop filing text and headlines from acting as Markdown or HTML."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"([\\`*_\[\]<>|~#$])", r"\\\1", text)
    return text


def safe_url(url):
    if not url or not re.fullmatch(r"https://[^\s<>()\[\]\"'\\]+", url):
        return None
    return url


def cite(ids):
    return " ".join(f"[{item}]" for item in ids)


def render_table(findings, question):
    """One row per metric, one column per company and fiscal year."""
    columns = list(
        dict.fromkeys((item.ticker, item.period_end) for item in findings)
    )
    rows = list(dict.fromkeys(item.row for item in findings))
    # Metrics the question names come first. The sort keeps other rows
    # in place.
    asked = extract_metrics(question)
    rows.sort(
        key=lambda row: row not in asked
        and row.removesuffix("_growth") not in asked
    )
    cells = {
        (item.row, item.ticker, item.period_end): item for item in findings
    }

    heads = [
        ticker + (f" (year ended {end})" if end else "")
        for ticker, end in columns
    ]
    lines = [
        "| Measure | " + " | ".join(heads) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for row in rows:
        label = metric_label(row)
        values = []
        for ticker, end in columns:
            item = cells.get((row, ticker, end))
            values.append(
                f"{escape(item.cell)} [{item.finding_id}]" if item else "n/a"
            )
        lines.append(
            f"| {escape(label[:1].upper() + label[1:])} | "
            + " | ".join(values)
            + " |"
        )
    lines.append("")

    for ticker in dict.fromkeys(ticker for ticker, _ in columns):
        ids = sorted(
            {
                evidence_id
                for item in findings
                if item.ticker == ticker
                for evidence_id in item.evidence_ids
            }
        )
        lines.append(f"{ticker} sources: {cite(ids)}  ")
    lines.append("")

    confirmed = sum(1 for item in findings if item.confirmed_by)
    if confirmed:
        lines += [
            f"{confirmed} of these {len(findings)} figures were also "
            "worked out by a second specialist from the same filings, "
            "and matched.",
            "",
        ]
    return lines


def render_report(response, chart_blocks=()):
    """`chart_blocks` are Markdown lines to place in a Charts section."""
    request = response.request
    lines = [
        f"# {escape(request.question)}",
        "",
        f"Information cutoff: {request.as_of}. "
        f"Companies: {', '.join(request.tickers) or 'none'}.",
        "",
    ]

    if response.message:
        lines += [escape(response.message), ""]

    if response.narrative:
        lines += ["## Summary", ""]
        lines += [
            " ".join(
                f"{escape(item.text)} {cite(item.finding_ids)}"
                for item in response.narrative
            ),
            "",
            "Written by a local language model. Its citations and numbers "
            "were checked against the findings below, but its wording "
            "was not.",
            "",
        ]
    if response.narrative_note:
        lines += [escape(response.narrative_note), ""]

    if response.plan.assumptions:
        lines += ["## How the question was read", ""]
        lines += [f"- {escape(item)}" for item in response.plan.assumptions]
        lines.append("")

    if chart_blocks:
        lines += ["## Charts", ""]
        for block in chart_blocks:
            lines += [block, ""]

    for agent, title in SECTIONS:
        findings = [item for item in response.findings if item.agent == agent]
        if not findings:
            continue
        lines += [f"## {title}", ""]
        figures = [item for item in findings if item.row]
        # One or two figures read better as sentences.
        as_table = len(figures) > 2
        if as_table:
            lines += render_table(figures, request.question)
            if agent == AgentName.RISK:
                lines += [
                    "Ratings use this project's own thresholds, "
                    "not an outside standard.",
                    "",
                ]
        for finding in findings:
            if as_table and finding.row:
                continue
            text = (
                f"- **{finding.finding_id}** {escape(finding.statement)} "
                f"{cite(finding.evidence_ids)}"
            )
            if finding.confirmed_by:
                names = " and ".join(
                    AGENT_LABELS[item].lower()
                    for item in finding.confirmed_by
                )
                text += f" (same figure from the {names})"
            lines.append(text)
        if lines[-1]:
            lines.append("")

    gaps = [
        item
        for item in response.outcomes
        if item.status != TaskStatus.ANSWERED
    ]
    warnings = [
        (outcome, warning)
        for outcome in response.outcomes
        if outcome.status == TaskStatus.ANSWERED
        for warning in outcome.warnings
    ]
    if gaps or warnings or response.plan.warnings:
        lines += ["## Gaps and warnings", ""]
        lines += [f"- {escape(item)}" for item in response.plan.warnings]
        for item in gaps:
            detail = "; ".join(item.warnings)
            text = (
                f"- {AGENT_LABELS[item.task.agent]} "
                f"{STATUS_LABELS[item.status]}: "
                f"“{escape(item.task.question)}”"
            )
            lines.append(text + (f" ({escape(detail)})" if detail else ""))
        lines += list(
            dict.fromkeys(
                f"- {AGENT_LABELS[outcome.task.agent]}: {escape(warning)}"
                for outcome, warning in warnings
            )
        )
        lines.append("")

    if response.rejected:
        lines += ["## Left out by the critic", ""]
        for item in response.rejected:
            lines.append(
                f"- {escape(item.finding.statement)} "
                f"Reason: {escape('; '.join(item.reasons))}"
            )
        lines.append("")

    if response.evidence:
        lines += ["## Sources", ""]
        for item in response.evidence:
            url = safe_url(item.url)
            label = escape(item.label)
            lines.append(
                f"- [{item.evidence_id}] "
                + (f"[{label}]({url})" if url else f"{label} (local dataset)")
            )
        lines.append("")

    lines += ["## Limitations", ""]
    lines += [f"- {escape(item)}" for item in response.limitations]
    if any(outcome.limitations for outcome in response.outcomes):
        lines.append(
            "- Each specialist's own limitations are in the JSON output."
        )
    return "\n".join(lines).rstrip() + "\n"
