from collections import Counter

from risk.taxonomy import RiskSeverity

from risk.unified_schemas import (
    CompanyRiskProfile,
    expected_pairs,
    make_coverage,
)


def build_company_profiles(
    request,
    indicators,
    findings,
):

    quantitative_expected = expected_pairs(
        request,
        ["financial", "market"],
    )

    qualitative_expected = expected_pairs(
        request,
        ["qualitative"],
    )

    profiles = []

    for ticker in request.tickers:

        company_indicators = [
            item
            for item in indicators
            if item.ticker == ticker
        ]

        company_findings = [
            item
            for item in findings
            if item.ticker == ticker
        ]

        quantitative_covered = {
            item.category
            for item in company_indicators
            if item.severity != RiskSeverity.UNASSESSED
        }

        qualitative_covered = {
            item.category
            for item in company_findings
        }

        evidence_ids = sorted({
            key
            for item in (
                company_indicators + company_findings
            )
            for key in item.evidence_ids
        })

        severity_distribution = Counter(
            item.severity.value
            for item in company_indicators
        )

        profiles.append(
            CompanyRiskProfile(
                ticker=ticker,
                indicator_ids=[
                    item.indicator_id
                    for item in company_indicators
                ],
                finding_ids=[
                    item.finding_id
                    for item in company_findings
                ],
                evidence_ids=evidence_ids,
                quantitative_coverage=make_coverage(
                    sum(
                        pair[0] == ticker
                        for pair in quantitative_expected
                    ),
                    len(quantitative_covered),
                ),
                qualitative_coverage=make_coverage(
                    sum(
                        pair[0] == ticker
                        for pair in qualitative_expected
                    ),
                    len(qualitative_covered),
                ),
                severity_distribution=dict(
                    severity_distribution
                ),
            )
        )

    return profiles
