from types import SimpleNamespace

import pytest

from verification.numeric_verifier import (
    FinancialNumericVerifier,
)

from verification.numeric_schemas import (
    NumericStatus,
)


def verify(claim, evidence):

    verifier = FinancialNumericVerifier()

    return verifier.verify_claim(
        SimpleNamespace(
            claim=claim,
            evidence_ids=["E001"],
        ),
        {"E001": evidence},
    )


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Revenue was $25.8 billion.",
            "Revenue was $25.8 billion.",
        ),
        (
            "Revenue was $25,800 million.",
            "Revenue was $25.8 billion.",
        ),
        (
            "Revenue increased by 14%.",
            "Revenue increased by 14 percent.",
        ),
        (
            "Margin increased by 1 percentage point.",
            "Margin increased by 100 bps.",
        ),
        (
            "Revenue increased in FY2025.",
            "Revenue increased in fiscal year 2025.",
        ),
        (
            "Revenue increased in Q3.",
            "Revenue increased in the third quarter.",
        ),
    ],
)
def test_matched_facts(claim, evidence):

    result = verify(claim, evidence)

    assert result.status == NumericStatus.MATCHED


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Revenue was $25.8 million.",
            "Revenue was $25.8 billion.",
        ),
        (
            "Revenue increased by 41%.",
            "Revenue increased by 14%.",
        ),
        (
            "Revenue was €5 billion.",
            "Revenue was $5 billion.",
        ),
        (
            "Margin increased by 1%.",
            "Margin increased by 100 bps.",
        ),
        (
            "Revenue increased in FY2024.",
            "Revenue increased in FY2025.",
        ),
        (
            "Revenue increased in Q4.",
            "Revenue increased in Q3.",
        ),
    ],
)
def test_unmatched_facts(claim, evidence):

    result = verify(claim, evidence)

    assert result.status == NumericStatus.UNMATCHED


def test_partial_match():

    result = verify(
        "Revenue was $25.8 billion, up 41%.",
        "Revenue was $25.8 billion, up 14%.",
    )

    assert result.status == NumericStatus.PARTIAL

    assert result.matched_facts == 1

    assert result.unmatched_facts == 1


def test_no_numeric_facts():

    result = verify(
        "Demand increased substantially.",
        "Demand increased substantially.",
    )

    assert result.status == (
        NumericStatus.NOT_APPLICABLE
    )


def test_multiple_evidence():

    verifier = FinancialNumericVerifier()

    result = verifier.verify_claim(
        SimpleNamespace(
            claim=(
                "Revenue was $5 billion "
                "in FY2025."
            ),
            evidence_ids=["E001", "E002"],
        ),
        {
            "E001": "Revenue was $5 billion.",
            "E002": "Fiscal year 2025.",
        },
    )

    assert result.status == NumericStatus.MATCHED


def test_unknown_evidence():

    verifier = FinancialNumericVerifier()

    with pytest.raises(ValueError):

        verifier.verify_claim(
            SimpleNamespace(
                claim="Revenue was $5 billion.",
                evidence_ids=["E999"],
            ),
            {},
        )


def test_missing_citations():

    verifier = FinancialNumericVerifier()

    with pytest.raises(ValueError):

        verifier.verify_claim(
            SimpleNamespace(
                claim="Revenue was $5 billion.",
                evidence_ids=[],
            ),
            {},
        )


def test_empty_report():

    verifier = FinancialNumericVerifier()

    report = verifier.verify([], {})

    assert report.total_claims == 0

    assert report.numeric_match_rate is None


def test_report_aggregation():

    verifier = FinancialNumericVerifier()

    claims = [
        SimpleNamespace(
            claim="Revenue was $5 billion.",
            evidence_ids=["E001"],
        ),
        SimpleNamespace(
            claim="Revenue was $8 billion.",
            evidence_ids=["E001"],
        ),
    ]

    report = verifier.verify(
        claims,
        {"E001": "Revenue was $5 billion."},
    )

    assert report.total_claims == 2

    assert report.matched_claims == 1

    assert report.unmatched_claims == 1

    assert report.numeric_match_rate == 0.5


def test_match_does_not_prove_semantic_support():

    result = verify(
        "Profit was $5 billion.",
        "Revenue was $5 billion.",
    )

    # Numeric equality alone is insufficient.
    # Semantic verification must reject
    # the incorrect financial metric.

    assert result.status == NumericStatus.MATCHED
