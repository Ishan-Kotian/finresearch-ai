from decimal import Decimal


def format_value(value, unit):

    if value is None:
        return "Unavailable"

    if unit == "%":
        return f"{value:,.2f}%"

    if unit == "USD/shares":
        return f"${value:,.2f}"

    if unit == "USD":

        if abs(value) >= Decimal("1000000000"):

            return (
                f"${value / Decimal('1000000000'):,.3f}B"
            )

        if abs(value) >= Decimal("1000000"):

            return (
                f"${value / Decimal('1000000'):,.3f}M"
            )

        return f"${value:,.2f}"

    return f"{value:,.4f}"


def display_statement(result):

    print("\n" + "=" * 75)

    print(
        f"FINRESEARCH AI — {result.request.ticker}"
    )

    print("=" * 75)

    print(
        "Reporting period:",
        result.request.start_date,
        "to",
        result.request.end_date,
    )

    print("Information cutoff:", result.request.as_of)

    print("Period type:", result.period_kind)

    sections = [

        ("INCOME STATEMENT", result.income_statement),

        ("BALANCE SHEET", result.balance_sheet),

        ("CASH FLOW STATEMENT", result.cash_flow_statement),
    ]

    for title, items in sections:

        print("\n" + title)

        print("-" * 75)

        for item in items:

            value = format_value(
                item.value,
                item.unit,
            )

            print(
                f"{item.display_name:40} {value:>20}"
            )

    print("\nDERIVED FINANCIAL METRICS")

    print("-" * 75)

    for metric in result.derived_metrics:

        value = format_value(
            metric.value,
            metric.unit,
        )

        print(
            f"{metric.metric:40} {value:>20}"
        )

    print("\nDATA COVERAGE")

    print("-" * 75)

    print(
        f"Available metrics: "
        f"{result.available_metrics}/{result.total_metrics}"
    )

    print(
        f"Coverage: {result.coverage_rate:.2%}"
    )

    print(
        f"Latency: {result.latency_ms:.2f} ms"
    )

    if result.missing_metrics:

        print(
            "Missing metrics:",
            result.missing_metrics,
        )

    if result.conflicting_metrics:

        print(
            "Conflicting metrics:",
            result.conflicting_metrics,
        )
