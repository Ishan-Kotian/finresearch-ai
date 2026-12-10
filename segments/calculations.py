from decimal import Decimal


ZERO = Decimal("0")
ONE = Decimal("1")


def decimal_value(value):

    result = Decimal(str(value))

    if not result.is_finite():
        raise ValueError("Nonfinite financial value")

    return result


def reconcile_revenue(
    segment_values,
    consolidated,
    absolute_tolerance=Decimal("1000"),
    relative_tolerance=Decimal("0.000001"),
):

    values = [
        decimal_value(value)
        for value in segment_values
    ]

    consolidated = decimal_value(consolidated)

    if not values:
        raise ValueError("Missing segment values")

    if consolidated <= ZERO:
        raise ValueError("Invalid consolidated revenue")

    if any(value < ZERO for value in values):
        raise ValueError("Negative segment revenue")

    total = sum(values, ZERO)

    difference = total - consolidated

    tolerance = max(
        absolute_tolerance,
        abs(consolidated) * relative_tolerance,
    )

    return {
        "segment_total": total,
        "consolidated_revenue": consolidated,
        "difference": difference,
        "tolerance": tolerance,
        "reconciled": abs(difference) <= tolerance,
    }


def concentration(segment_values):

    values = [
        decimal_value(value)
        for value in segment_values
    ]

    if not values or any(
        value < ZERO for value in values
    ):
        raise ValueError("Invalid segment values")

    total = sum(values, ZERO)

    if total <= ZERO:
        raise ValueError("Invalid segment total")

    shares = [
        value / total for value in values
    ]

    hhi = sum(
        (share ** 2 for share in shares),
        ZERO,
    )

    return {
        "shares": shares,
        "hhi": hhi,
        "effective_segments": ONE / hhi,
        "largest_segment_share": max(shares),
    }


def growth(current, prior):

    current = decimal_value(current)

    prior = decimal_value(prior)

    if prior <= ZERO:
        return None

    return (current - prior) / prior


def growth_contribution(
    current_segment,
    prior_segment,
    prior_consolidated,
):

    denominator = decimal_value(prior_consolidated)

    if denominator <= ZERO:
        return None

    return (
        decimal_value(current_segment)
        - decimal_value(prior_segment)
    ) / denominator


def operating_margin(operating_income, revenue):

    revenue = decimal_value(revenue)

    if revenue <= ZERO:
        return None

    return decimal_value(operating_income) / revenue
