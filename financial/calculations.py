from decimal import Decimal, InvalidOperation


def to_decimal(value):

    if isinstance(value, bool):
        raise ValueError("Boolean is not a financial value")

    try:

        result = Decimal(str(value))

    except (InvalidOperation, ValueError, TypeError):

        raise ValueError(
            f"Invalid financial value: {value}"
        )

    if not result.is_finite():
        raise ValueError("Non-finite financial value")

    return result


def safe_divide(numerator, denominator):

    numerator = to_decimal(numerator)

    denominator = to_decimal(denominator)

    if denominator == 0:
        return None

    return numerator / denominator


def percentage_ratio(numerator, denominator):

    result = safe_divide(
        numerator,
        denominator,
    )

    if result is None:
        return None

    return result * Decimal("100")


def year_over_year_growth(current, previous):

    current = to_decimal(current)

    previous = to_decimal(previous)

    if previous <= 0:
        return None

    return (
        (current - previous)
        / previous
        * Decimal("100")
    )


def gross_margin(gross_profit, revenue):

    return percentage_ratio(
        gross_profit,
        revenue,
    )


def operating_margin(operating_income, revenue):

    return percentage_ratio(
        operating_income,
        revenue,
    )


def net_profit_margin(net_income, revenue):

    return percentage_ratio(
        net_income,
        revenue,
    )


def free_cash_flow(operating_cash_flow, capex):

    cash_flow = to_decimal(operating_cash_flow)

    capex = to_decimal(capex)

    if capex < 0:

        raise ValueError(
            "CapEx must be supplied as a positive expenditure"
        )

    return cash_flow - capex


def current_ratio(current_assets, current_liabilities):

    return safe_divide(
        current_assets,
        current_liabilities,
    )


def average_balance(opening, closing):

    return (
        to_decimal(opening)
        + to_decimal(closing)
    ) / Decimal("2")


def return_on_assets(
    net_income,
    opening_assets,
    closing_assets,
):

    assets = average_balance(
        opening_assets,
        closing_assets,
    )

    if assets <= 0:
        return None

    return percentage_ratio(
        net_income,
        assets,
    )


def return_on_equity(
    net_income,
    opening_equity,
    closing_equity,
):

    equity = average_balance(
        opening_equity,
        closing_equity,
    )

    if equity <= 0:
        return None

    return percentage_ratio(
        net_income,
        equity,
    )


def research_intensity(rd_expenses, revenue):

    return percentage_ratio(
        rd_expenses,
        revenue,
    )
