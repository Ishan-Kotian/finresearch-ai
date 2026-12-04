from datetime import timedelta

from financial.fiscal_calendar import (
    FinancialFiscalCalendar,
)

from financial.period_classifier import (
    parse_date,
    classify_period,
)

from financial.period_schemas import PeriodKind

from financial.period_resolver import (
    FinancialPeriodResolver,
)


def discover_quarters(facts, as_of):

    cutoff = parse_date(as_of)

    eligible = facts[

        facts["filed_date"].map(parse_date)
        .map(lambda value: value is not None
             and value <= cutoff)

        &

        facts["end_date"].map(parse_date)
        .map(lambda value: value is not None
             and value <= cutoff)
    ].copy()

    calendar = FinancialFiscalCalendar(eligible)

    resolver = FinancialPeriodResolver(calendar)

    revenue = eligible[
        eligible["metric"] == "revenue"
    ]

    observed = {}

    for record in revenue.to_dict("records"):

        period = resolver.resolve(record)

        if (
            period.fiscal_year is None
            or period.fiscal_quarter is None
            or period.period_kind != PeriodKind.QUARTER
        ):

            continue

        key = (

            period.ticker,

            period.fiscal_year,

            period.fiscal_quarter,
        )

        observed.setdefault(key, set()).add(

            (
                period.start_date,
                period.end_date,
            )
        )

    quarters = []

    for ticker, years in calendar.boundaries.items():

        for year in years:

            previous_end = (
                year.start_date - timedelta(days=1)
            )

            for quarter in range(1, 5):

                key = (
                    ticker,
                    year.fiscal_year,
                    quarter,
                )

                candidates = observed.get(key, set())

                if len(candidates) == 1:

                    start, end = next(iter(candidates))

                elif (
                    quarter == 4
                    and not candidates
                    and previous_end is not None
                ):

                    start = previous_end + timedelta(days=1)

                    end = year.end_date

                else:

                    previous_end = None

                    continue

                if (
                    previous_end is not None
                    and start
                    != previous_end + timedelta(days=1)
                ):

                    previous_end = None

                    continue

                if (
                    quarter == 4
                    and end != year.end_date
                ):

                    previous_end = None

                    continue

                if classify_period(
                    start, end
                ) != PeriodKind.QUARTER:

                    previous_end = None

                    continue

                quarters.append({

                    "ticker": ticker,

                    "fiscal_year": year.fiscal_year,

                    "fiscal_year_start": year.start_date,

                    "quarter": quarter,

                    "quarter_start": start,

                    "quarter_end": end,
                })

                previous_end = end

    return quarters
