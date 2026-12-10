from decimal import Decimal

from competitor.taxonomy import CompetitorStatus


ACCEPTED = {
    CompetitorStatus.SUCCESS,
    CompetitorStatus.PARTIAL,
}


def format_metric(value, unit):

    if value is None:
        return "Unavailable"

    value = Decimal(str(value))

    if unit == "ratio":
        return f"{value:.2%}"

    if unit == "USD":
        return f"${value:,.2f}"

    return str(value)


def render_financial(data):

    lines = ["FINANCIAL BENCHMARKING"]

    for item in data.get("values", []):

        value = format_metric(
            item.get("value"),
            item.get("unit"),
        )

        citations = ", ".join(
            "financial:" + ref
            for ref in item.get("evidence_ids", [])
        )

        lines.append(
            f"{item['ticker']} | "
            f"{item['metric']}: {value}"
        )

        if item.get("period_end"):

            lines.append(
                f"  Fiscal period: "
                f"{item.get('period_start')} to "
                f"{item.get('period_end')}"
            )

        if citations:
            lines.append(f"  Evidence: {citations}")

        if item.get("reason"):
            lines.append(f"  Note: {item['reason']}")

    for item in data.get("summaries", []):

        if item.get("comparable"):

            lines.append(
                f"{item['metric']} ranks: "
                f"{item.get('ranks', {})}"
            )

        else:

            lines.append(
                f"{item['metric']}: ranking withheld"
            )

    return lines


def render_market(data):

    lines = ["MARKET BENCHMARKING"]

    sources = {
        item["ticker"]: item
        for item in data.get("evidence", [])
    }

    for item in data.get("companies", []):

        lines.append(
            f"{item['ticker']} cumulative return: "
            f"{item['cumulative_return']:.2%}"
        )

        volatility = item.get("annualized_volatility")

        if volatility is not None:

            lines.append(
                f"  Annualized volatility: {volatility:.2%}"
            )

        lines.append(
            f"  Maximum drawdown: "
            f"{item['maximum_drawdown']:.2%}"
        )

        source = sources.get(item["ticker"])

        if source:

            lines.append(
                f"  Market observations: "
                f"{source['first_observation']} to "
                f"{source['last_observation']}"
            )

            lines.append(
                f"  Series SHA256: "
                f"{source['series_sha256']}"
            )

    relative = data.get("relative")

    if relative:

        lines.append(
            "Relative return against peer benchmark: "
            f"{relative['relative_return']:.2%}"
        )

    return lines


def render_qualitative(data):

    lines = ["SEC COMPETITIVE POSITIONING"]

    for finding in data.get("findings", []):

        citations = ", ".join(
            "qualitative:" + ref
            for ref in finding.get("evidence_ids", [])
        )

        lines.append(
            f"{finding['ticker']} | "
            f"{finding['dimension']}"
        )

        lines.append(
            f"  Company disclosure: {finding['claim']}"
        )

        lines.append(f"  Evidence: {citations}")

    lines.append(
        "Findings are company disclosures, "
        "not independently established facts."
    )

    return lines


def render_segments(domain, data):

    lines = [domain.upper()]

    for row in data.get("segments", []):

        identity = (
            row.get("canonical_id")
            or row.get("member")
            or "Unknown segment"
        )

        lines.append(str(identity))

        for key in [
            "revenue",
            "prior_revenue",
            "current_revenue",
            "revenue_change",
            "revenue_growth",
            "growth_contribution",
        ]:

            if row.get(key) is not None:

                unit = (
                    "ratio"
                    if key in {
                        "revenue_growth",
                        "growth_contribution",
                    }
                    else "USD"
                )

                lines.append(
                    f"  {key}: "
                    f"{format_metric(row[key], unit)}"
                )

        for key in [
            "revenue_fact_id",
            "prior_fact_id",
            "current_fact_id",
        ]:

            if row.get(key):

                lines.append(
                    f"  Evidence: {domain}:{row[key]}"
                )

    return lines


def render_competitor_report(result):

    lines = [

        "COMPETITOR INTELLIGENCE REPORT",

        f"Target: {result.request.target}",

        f"Peers: {', '.join(result.request.peers)}",

        f"Information cutoff: {result.request.as_of}",

        f"Status: {result.status.value}",

        f"Domain coverage: "
        f"{result.coverage.coverage_ratio:.1%}",

        "",
    ]

    for item in result.results:

        domain = item.domain.value

        if item.status not in ACCEPTED:

            lines.append(
                f"{domain.upper()}: "
                f"{item.status.value}"
            )

            lines.extend(item.warnings)

            lines.append("")

            continue

        data = item.data

        if domain == "financial":

            lines.extend(render_financial(data))

        elif domain == "market":

            lines.extend(render_market(data))

        elif domain == "qualitative":

            lines.extend(render_qualitative(data))

        else:

            lines.extend(
                render_segments(domain, data)
            )

        lines.append("")

    lines.append("LIMITATIONS")

    lines.extend(result.limitations)

    lines.append(
        "Research coverage is not a measure of accuracy."
    )

    return "\n".join(lines)
