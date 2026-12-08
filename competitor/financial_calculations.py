from decimal import (
    Decimal,
    InvalidOperation,
    localcontext,
)


def finite_decimal(value):

    if value is None or isinstance(value, bool):
        return None

    try:

        result = Decimal(str(value))

        return result if result.is_finite() else None

    except (InvalidOperation, ValueError, TypeError):

        return None


def safe_ratio(numerator, denominator):

    numerator = finite_decimal(numerator)

    denominator = finite_decimal(denominator)

    if numerator is None or denominator is None:
        return None

    if denominator <= 0:
        return None

    return numerator / denominator


def growth(current, previous):

    current = finite_decimal(current)

    previous = finite_decimal(previous)

    if current is None or previous is None:
        return None

    if previous <= 0:
        return None

    return (current - previous) / previous


def calculate_metric(name, current, prior=None):

    prior = prior or {}

    current = {
        key: finite_decimal(value)
        for key, value in current.items()
    }

    prior = {
        key: finite_decimal(value)
        for key, value in prior.items()
    }

    if any(value is None for value in current.values()):
        return None

    if any(value is None for value in prior.values()):
        return None

    with localcontext() as context:

        context.prec = 34

        if name in {
            "revenue",
            "operating_income",
            "net_income",
        }:

            value = current.get(name)

            if name == "revenue" and value is not None:

                if value < 0:
                    return None

            return value

        ratios = {
            "gross_margin":
                ("gross_profit", "revenue"),

            "operating_margin":
                ("operating_income", "revenue"),

            "net_profit_margin":
                ("net_income", "revenue"),

            "rd_intensity":
                ("rd_expense", "revenue"),

            "operating_cash_flow_margin":
                ("operating_cash_flow", "revenue"),

            "liabilities_to_assets":
                ("total_liabilities", "total_assets"),

            "cash_to_assets":
                ("cash_equivalents", "total_assets"),
        }

        if name in ratios:

            numerator, denominator = ratios[name]

            value = current.get(numerator)

            if numerator in {
                "rd_expense",
                "total_liabilities",
                "cash_equivalents",
            }:

                if value is None or value < 0:
                    return None

            return safe_ratio(
                value,
                current.get(denominator),
            )

        if name == "revenue_growth":

            value = current.get("revenue")

            if value is None or value < 0:
                return None

            return growth(
                value,
                prior.get("revenue"),
            )

        if name == "net_income_growth":

            return growth(
                current.get("net_income"),
                prior.get("net_income"),
            )

        if name in {
            "free_cash_flow",
            "free_cash_flow_margin",
        }:

            ocf = current.get("operating_cash_flow")

            capex = current.get("capital_expenditure")

            if ocf is None or capex is None:
                return None

            if capex < 0:
                return None

            fcf = ocf - capex

            if name == "free_cash_flow":
                return fcf

            return safe_ratio(
                fcf,
                current.get("revenue"),
            )

        if name == "return_on_assets":

            assets = current.get("total_assets")

            previous_assets = prior.get("total_assets")

            if assets is None or previous_assets is None:
                return None

            if assets <= 0 or previous_assets <= 0:
                return None

            average_assets = (
                assets + previous_assets
            ) / Decimal("2")

            return safe_ratio(
                current.get("net_income"),
                average_assets,
            )

        raise ValueError(
            f"Unsupported metric: {name}"
        )
