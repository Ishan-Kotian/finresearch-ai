import pandas as pd

from financial.period_schemas import PeriodKind


def parse_date(value):

    if value is None or pd.isna(value):
        return None

    result = pd.Timestamp(value)

    return result.date()


def duration_days(start_date, end_date):

    start = parse_date(start_date)
    end = parse_date(end_date)

    if start is None or end is None:
        raise ValueError("Missing reporting dates")

    if start > end:
        raise ValueError("Invalid reporting period")

    return (end - start).days + 1


def classify_period(start_date, end_date):

    start = parse_date(start_date)
    end = parse_date(end_date)

    if end is None:
        raise ValueError("Missing reporting end date")

    if start is None:
        return PeriodKind.INSTANT

    days = duration_days(start, end)

    if 80 <= days <= 105:
        return PeriodKind.QUARTER

    if 165 <= days <= 200:
        return PeriodKind.YTD_6M

    if 250 <= days <= 295:
        return PeriodKind.YTD_9M

    if 350 <= days <= 385:
        return PeriodKind.ANNUAL

    return PeriodKind.OTHER
