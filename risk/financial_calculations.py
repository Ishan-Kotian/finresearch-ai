from decimal import Decimal, InvalidOperation


def finite_decimal(value):

    if value is None or isinstance(value, bool):
        return None

    try:

        result = Decimal(str(value))

    except (InvalidOperation, ValueError, TypeError):

        return None

    return result if result.is_finite() else None


def safe_ratio(numerator, denominator):

    numerator = finite_decimal(numerator)

    denominator = finite_decimal(denominator)

    if numerator is None or denominator is None:
        return None

    if denominator <= 0:
        return None

    return numerator / denominator


def calculate_current_ratio(
    current_assets,
    current_liabilities,
):

    assets = finite_decimal(current_assets)

    if assets is None or assets < 0:
        return None

    return safe_ratio(
        assets,
        current_liabilities,
    )


def calculate_cash_ratio(
    cash,
    current_liabilities,
):

    cash = finite_decimal(cash)

    if cash is None or cash < 0:
        return None

    return safe_ratio(
        cash,
        current_liabilities,
    )


def calculate_liabilities_to_assets(
    liabilities,
    assets,
):

    liabilities = finite_decimal(liabilities)

    if liabilities is None or liabilities < 0:
        return None

    return safe_ratio(
        liabilities,
        assets,
    )


def calculate_equity_to_assets(
    equity,
    assets,
):

    return safe_ratio(
        equity,
        assets,
    )


def calculate_margin(
    income,
    revenue,
):

    return safe_ratio(
        income,
        revenue,
    )


def calculate_fcf_margin(
    operating_cash_flow,
    capital_expenditure,
    revenue,
):

    ocf = finite_decimal(
        operating_cash_flow
    )

    capex = finite_decimal(
        capital_expenditure
    )

    if ocf is None or capex is None:
        return None

    if capex < 0:
        return None

    return safe_ratio(
        ocf - capex,
        revenue,
    )


def calculate_growth(
    current,
    previous,
):

    current = finite_decimal(current)

    previous = finite_decimal(previous)

    if current is None or previous is None:
        return None

    # Percentage growth is withheld when
    # the previous value is zero or negative.

    if previous <= 0:
        return None

    return (current - previous) / previous
