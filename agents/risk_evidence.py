from decimal import Decimal


def money(value):

    return f"${Decimal(str(value)):,.2f}"


def percentage(value):

    if value is None:
        return "Unavailable"

    return f"{Decimal(str(value)):.2%}"


def render_risk_report(
    engine,
    payload,
    request,
):

    lines = [
        "FINRESEARCH AI — RISK INTELLIGENCE",
        "",
        f"Companies: {', '.join(request.tickers)}",
        f"Information cutoff: {request.as_of}",
        f"Analysis: {request.intent.value}",
        "",
    ]

    if engine == "unified_risk":

        quantitative = payload[
            "quantitative_coverage"
        ]

        qualitative = payload[
            "qualitative_coverage"
        ]

        lines.extend([
            "EVIDENCE COVERAGE",
            (
                "Quantitative categories: "
                f"{quantitative['assessed']}/"
                f"{quantitative['requested']}"
            ),
            (
                "Qualitative categories: "
                f"{qualitative['assessed']}/"
                f"{qualitative['requested']}"
            ),
            "",
            "QUANTITATIVE RISK INDICATORS",
        ])

        for item in payload["indicators"]:

            value = item.get("value")

            value_text = (
                "Unavailable"
                if value is None
                else f"{value:.6g}"
            )

            citations = ", ".join(
                item["evidence_ids"]
            )

            lines.append(
                f"- {item['ticker']} | "
                f"{item['name']} | "
                f"{value_text} | "
                f"{item['severity']} "
                f"[{citations}]"
            )

            lines.append(
                f"  {item['rationale']}"
            )

        lines.extend([
            "",
            "QUALITATIVE SEC DISCLOSURES",
        ])

        for item in payload["findings"]:

            citations = ", ".join(
                item["evidence_ids"]
            )

            lines.append(
                f"- {item['ticker']} | "
                f"{item['category']} "
                f"[{citations}]"
            )

        lines.append(
            "Full verified finding records are "
            "included in structured data."
        )

    elif engine == "financial_stress":

        impact = payload["impact"]

        lines.extend([
            "HYPOTHETICAL FINANCIAL SCENARIO",
            (
                "Scenario: "
                f"{request.assumptions.name}"
            ),
            (
                "Revenue shock: "
                f"{percentage(request.assumptions.revenue_shock)}"
            ),
            (
                "Margin shock: "
                f"{request.assumptions.margin_shock_bps} bps"
            ),
            "",
        ])

        for field in (
            "baseline_revenue",
            "stressed_revenue",
            "baseline_operating_income",
            "stressed_operating_income",
            "operating_income_change",
        ):

            lines.append(
                f"{field.replace('_', ' ').title()}: "
                f"{money(impact[field])}"
            )

        lines.append(
            "Operating income change: "
            + percentage(
                impact["operating_income_change_pct"]
            )
        )

        lines.append(
            "Stressed current ratio: "
            + str(
                impact["stressed_current_ratio"]
                if impact["stressed_current_ratio"]
                is not None
                else "Unavailable"
            )
        )

        lines.extend([
            "",
            "FINANCIAL BASELINE EVIDENCE",
        ])

        for item in payload["evidence"]:

            lines.append(
                f"- {item['metadata']['metric']}: "
                f"[{item['evidence_id']}]"
            )

    elif engine in {
        "portfolio_stress",
        "historical_replay",
    }:

        lines.append(
            "HISTORICAL REPLAY"
            if engine == "historical_replay"
            else "HYPOTHETICAL PORTFOLIO SCENARIO"
        )

        lines.extend([
            (
                "Initial portfolio: "
                + money(payload["initial_value"])
            ),
            (
                "Stressed portfolio: "
                + money(payload["stressed_value"])
            ),
            (
                "Portfolio return: "
                + percentage(payload["portfolio_return"])
            ),
            (
                "Profit/loss: "
                + money(payload["profit_loss"])
            ),
            "",
            "LOSS CONTRIBUTIONS",
        ])

        for ticker, value in (
            payload["loss_contributions"].items()
        ):

            lines.append(
                f"- {ticker}: {money(value)}"
            )

        if engine == "historical_replay":

            lines.extend([
                "",
                "HISTORICAL MARKET EVIDENCE",
            ])

            for source in payload["sources"]:

                lines.append(
                    f"- {source['ticker']}: "
                    f"{source['first_observation']} "
                    f"to {source['last_observation']} | "
                    f"{percentage(source['historical_return'])}"
                )

    lines.extend([
        "",
        "LIMITATIONS",
    ])

    for limitation in payload.get(
        "limitations",
        [],
    ):

        lines.append(f"- {limitation}")

    lines.append(
        "- Research output, not a forecast "
        "or investment recommendation."
    )

    return "\n".join(lines)
