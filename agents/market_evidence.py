import math


PERCENTAGE_FIELDS = {
    "cumulative_return",
    "annualized_return",
    "cagr",
    "mean_daily_return",
    "annualized_volatility",
    "downside_deviation",
    "maximum_drawdown",
    "current_drawdown",
    "historical_var",
    "expected_shortfall",
    "best_daily_return",
    "worst_daily_return",
    "positive_day_ratio",
    "negative_day_ratio",
    "relative_return",
    "tracking_error",
    "rolling_volatility_20",
    "rolling_volatility_60",
    "rolling_drawdown_252",
    "roc_10",
    "roc_20",
}


def format_value(key, value):

    if value is None:
        return "Unavailable"

    if isinstance(value, bool):
        return str(value)

    if isinstance(value, (int, float)):

        if not math.isfinite(value):
            return "Unavailable"

        if key in PERCENTAGE_FIELDS:
            return f"{value:.2%}"

        return f"{value:,.4f}"

    return str(value)


def format_metrics(metrics):

    lines = []

    for key, value in metrics.items():

        if isinstance(value, (dict, list)):
            continue

        label = key.replace("_", " ").title()

        lines.append(
            f"- {label}: {format_value(key, value)}"
        )

    return lines


def render_market_evidence(
    tool_name,
    payload,
    limitations=None,
):

    request = payload.get("request", {})

    lines = [
        "Historical Market Research",
        "",
        f"Tool: {tool_name}",
        f"Period: {request.get('start_date')} "
        f"to {request.get('end_date')}",
        f"Information cutoff: {request.get('as_of')}",
        f"Price basis: {request.get('price_type')}",
    ]

    if request.get("ticker"):

        lines.append(
            f"Company: {request['ticker']}"
        )

    if request.get("tickers"):

        lines.append(
            "Companies: "
            + ", ".join(request["tickers"])
        )

    if request.get("benchmark_ticker"):

        lines.append(
            "Benchmark: "
            + request["benchmark_ticker"]
        )

    if "risk_free_rate" in request:

        lines.append(
            f"Annual risk-free rate assumption: "
            f"{request['risk_free_rate']:.2%}"
        )

    if "confidence_level" in request:

        lines.append(
            f"Tail-risk confidence level: "
            f"{request['confidence_level']:.2%}"
        )

    if payload.get("first_observation"):

        lines.append(
            "First observation: "
            + payload["first_observation"]
        )

    if payload.get("last_observation"):

        lines.append(
            "Last observation: "
            + payload["last_observation"]
        )

    if payload.get("metrics"):

        lines.extend(["", "Performance Metrics"])

        lines.extend(
            format_metrics(payload["metrics"])
        )

    if payload.get("snapshot"):

        lines.extend(["", "Technical Indicators"])

        lines.extend(
            format_metrics(payload["snapshot"])
        )

    if payload.get("company_statistics"):

        for company in payload["company_statistics"]:

            lines.extend([
                "",
                f"Company: {company['ticker']}",
            ])

            lines.extend(
                format_metrics({
                    key: value
                    for key, value in company.items()
                    if key != "ticker"
                })
            )

    if payload.get("portfolio"):

        portfolio = payload["portfolio"]

        lines.extend(["", "Portfolio Analytics"])

        lines.extend(format_metrics(portfolio))

        lines.extend(["", "Portfolio Weights"])

        for ticker, weight in portfolio.get(
            "weights", {}
        ).items():

            lines.append(
                f"- {ticker}: {weight:.2%}"
            )

        lines.extend(["", "Risk Contributions"])

        for ticker, contribution in portfolio.get(
            "percentage_risk_contributions", {}
        ).items():

            lines.append(
                f"- {ticker}: {contribution:.2%}"
            )

    for field in (
        "correlation_matrix",
        "covariance_matrix",
    ):

        matrix = payload.get(field)

        if not matrix:
            continue

        lines.extend([
            "",
            field.replace("_", " ").title(),
        ])

        for ticker, row in matrix.items():

            values = ", ".join(
                f"{other}: {format_value(field, value)}"
                for other, value in row.items()
            )

            lines.append(f"- {ticker}: {values}")

    observations = payload.get("observations", [])

    if observations:

        lines.extend([
            "",
            "Historical Observations",
            f"Total records: {len(observations)}",
            "Latest five records:",
        ])

        for row in observations[-5:]:

            price_type = request.get(
                "price_type", "adj_close"
            )

            lines.append(
                f"- {row['date']}: "
                f"{format_value('price', row.get(price_type))}"
            )

        lines.append(
            "Full observations are available "
            "in the structured tool output."
        )

    if limitations:

        lines.extend(["", "Limitations"])

        lines.extend(
            f"- {item}"
            for item in limitations
        )

    return "\n".join(lines)
