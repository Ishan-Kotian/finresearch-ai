from types import SimpleNamespace

import pytest

from verification.fact_alignment import (
    FinancialFactAlignmentEngine,
)

from verification.fact_schemas import (
    FactAlignmentStatus,
)


def verify(claim, evidence):

    engine = FinancialFactAlignmentEngine()

    return engine.verify_claim(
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
            "Revenue was $5 billion.",
            "Revenue was $5 billion.",
        ),
        (
            "Revenue was $500 million.",
            "Net sales were $0.5 billion.",
        ),
        (
            "Revenue increased by 10%.",
            "Revenue grew by 10%.",
        ),
        (
            "Gross margin increased by 1 percentage point.",
            "Gross margin increased by 100 bps.",
        ),
        (
            "Revenue was $5 billion in FY2025.",
            "Revenue was $5 billion in fiscal year 2025.",
        ),
        (
            "Revenue was $5 billion in Q3.",
            "Revenue was $5 billion in the third quarter.",
        ),
    ],
)
def test_matching_facts(claim, evidence):

    assert verify(
        claim, evidence
    ).status == FactAlignmentStatus.MATCHED


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Revenue was $18 billion.",
            "Revenue was $30 billion and "
            "operating income was $18 billion.",
        ),
        (
            "Operating income was $30 billion.",
            "Revenue was $30 billion and "
            "operating income was $18 billion.",
        ),
        (
            "Revenue increased by 10%.",
            "Revenue declined by 10%.",
        ),
        (
            "Revenue was $5 billion in FY2025.",
            "Revenue was $5 billion in FY2024.",
        ),
        (
            "Revenue was $5 billion in Q3.",
            "Revenue was $5 billion in Q4.",
        ),
        (
            "Revenue was $5 million.",
            "Revenue was $5 billion.",
        ),
        (
            "Revenue was USD 5 billion.",
            "Revenue was EUR 5 billion.",
        ),
        (
            "Gross margin increased by 1%.",
            "Gross margin increased by 100 bps.",
        ),
        (
            "Revenue was $5 billion in FY2025.",
            "Revenue was $5 billion.",
        ),
    ],
)
def test_mismatched_facts(claim, evidence):

    assert verify(
        claim, evidence
    ).status == FactAlignmentStatus.MISMATCHED


def test_non_numeric_claim():

    result = verify(
        "Demand increased.",
        "Demand increased.",
    )

    assert result.status == (
        FactAlignmentStatus.NOT_APPLICABLE
    )


def test_ambiguous_claim():

    result = verify(
        "Revenue and operating income were "
        "$5 billion and $2 billion, respectively.",
        "Revenue was $5 billion.",
    )

    assert result.status == (
        FactAlignmentStatus.AMBIGUOUS
    )


def test_ambiguous_evidence():

    result = verify(
        "Revenue was $5 billion in FY2025.",
        "Revenue was $5 billion in FY2024 "
        "and $8 billion in FY2025.",
    )

    assert result.status == (
        FactAlignmentStatus.AMBIGUOUS
    )


def test_company_mismatch():

    engine = FinancialFactAlignmentEngine()

    result = engine.verify_claim(
        SimpleNamespace(
            claim="Revenue was $5 billion.",
            evidence_ids=["E001"],
        ),
        {
            "E001": SimpleNamespace(
                text="Revenue was $5 billion.",
                ticker="AMD",
            )
        },
        company="NVDA",
    )

    assert result.status == (
        FactAlignmentStatus.MISMATCHED
    )


def test_unknown_evidence():

    engine = FinancialFactAlignmentEngine()

    with pytest.raises(ValueError):

        engine.verify_claim(
            SimpleNamespace(
                claim="Revenue was $5 billion.",
                evidence_ids=["E999"],
            ),
            {},
        )


def test_missing_citations():

    engine = FinancialFactAlignmentEngine()

    with pytest.raises(ValueError):

        engine.verify_claim(
            SimpleNamespace(
                claim="Revenue was $5 billion.",
                evidence_ids=[],
            ),
            {},
        )


def test_disallow_cross_passage_pooling():

    engine = FinancialFactAlignmentEngine()

    result = engine.verify_claim(
        SimpleNamespace(
            claim=(
                "Revenue was $5 billion and "
                "operating income was $2 billion."
            ),
            evidence_ids=["E001", "E002"],
        ),
        {
            "E001": "Revenue was $5 billion.",
            "E002": "Operating income was $2 billion.",
        },
    )

    assert result.status == (
        FactAlignmentStatus.AMBIGUOUS
    )
