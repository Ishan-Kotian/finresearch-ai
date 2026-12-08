from statistics import median

from competitor.metric_registry import (
    COMPETITOR_METRICS,
)

from competitor.taxonomy import RankingDirection

from competitor.settings import (
    MAX_FISCAL_YEAR_END_GAP_DAYS,
)

from competitor.financial_schemas import (
    PeerMetricSummary,
)


def fiscal_comparability(values, requires_prior=False):

    if not values or any(
        item.value is None
        for item in values
    ):
        return False, "Incomplete metric coverage"

    starts = [item.period_start for item in values]

    ends = [item.period_end for item in values]

    if any(item is None for item in starts + ends):
        return False, "Missing fiscal boundaries"

    end_gap = (max(ends) - min(ends)).days

    if end_gap > MAX_FISCAL_YEAR_END_GAP_DAYS:

        return False, (
            f"Fiscal year-end gap: {end_gap} days"
        )

    durations = [
        (end - start).days + 1
        for start, end in zip(starts, ends)
    ]

    if max(durations) - min(durations) > 7:

        return False, "Annual period durations differ"

    if requires_prior:

        prior_starts = [
            item.prior_period_start
            for item in values
        ]

        prior_ends = [
            item.prior_period_end
            for item in values
        ]

        if any(
            item is None
            for item in prior_starts + prior_ends
        ):

            return False, "Missing prior fiscal boundaries"

        if (
            max(prior_ends) - min(prior_ends)
        ).days > MAX_FISCAL_YEAR_END_GAP_DAYS:

            return False, "Prior fiscal periods misaligned"

        prior_durations = [
            (end - start).days + 1
            for start, end in zip(
                prior_starts,
                prior_ends,
            )
        ]

        if max(prior_durations) - min(prior_durations) > 7:

            return False, "Prior annual durations differ"

    return True, None


def calculate_ranks(values, direction):

    if direction == RankingDirection.NONE:
        return {}

    ordered = sorted(
        values.items(),
        key=lambda item: item[1],
        reverse=direction == RankingDirection.HIGHER,
    )

    ranks = {}

    previous_value = None

    previous_rank = 0

    for index, (ticker, value) in enumerate(
        ordered,
        start=1,
    ):

        rank = (
            previous_rank
            if value == previous_value
            else index
        )

        ranks[ticker] = rank

        previous_value = value

        previous_rank = rank

    return ranks


def summarize_metric(metric, values):

    spec = COMPETITOR_METRICS[metric]

    available = {
        item.ticker: item.value
        for item in values
        if item.value is not None
    }

    comparable, reason = fiscal_comparability(
        values,
        requires_prior=spec.requires_prior_year,
    )

    if not comparable:

        return PeerMetricSummary(
            metric=metric,
            unit=spec.unit,
            comparable=False,
            available_companies=len(available),
            requested_companies=len(values),
            reason=reason,
        )

    cohort_median = median(
        available.values()
    )

    return PeerMetricSummary(
        metric=metric,
        unit=spec.unit,
        comparable=True,
        available_companies=len(available),
        requested_companies=len(values),
        cohort_median=cohort_median,
        ranks=calculate_ranks(
            available,
            spec.ranking,
        ),
        gaps_to_median={
            ticker: value - cohort_median
            for ticker, value in available.items()
        },
    )
