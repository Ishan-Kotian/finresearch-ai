from types import SimpleNamespace

import pytest

from verification.financial_metrics import (
    extract_financial_metrics,
    check_metric_alignment,
)

from verification.financial_normalizer import (
    normalize_financial_text,
)

from verification.financial_nli_adapter import (
    FinancialNLIAdapter,
)

from verification.combined_verifier import (
    CombinedFinancialVerifier,
)

from verification.schemas import VerificationStatus


@pytest.mark.parametrize(
    "text,metric",
    [
        ("Revenue increased.", "revenue"),
        ("Net sales increased.", "revenue"),
        ("Operating profit grew.", "operating_income"),
        ("Net earnings grew.", "net_income"),
        ("Gross margin increased.", "gross_margin"),
        ("Operating cash flow grew.", "operating_cash_flow"),
        ("Capital spending increased.", "capital_expenditure"),
        ("EPS increased.", "earnings_per_share"),
        ("Cost of revenue increased.", "cost_of_revenue"),
        ("Free cash flow increased.", "free_cash_flow"),
    ],
)
def test_metric_extraction(text, metric):

    assert extract_financial_metrics(text) == {metric}


@pytest.mark.parametrize(
    "claim,evidence",
    [
        ("Revenue was $5 billion.",
         "Operating profit was $5 billion."),

        ("Net income was $5 billion.",
         "Revenue was $5 billion."),

        ("Free cash flow was $5 billion.",
         "Operating cash flow was $5 billion."),

        ("Gross margin was 50%.",
         "Operating margin was 50%."),
    ],
)
def test_metric_mismatch(claim, evidence):

    assert not check_metric_alignment(
        claim, evidence
    )["aligned"]


@pytest.mark.parametrize(
    "claim,evidence",
    [
        ("Revenue increased.", "Net sales increased."),
        ("Operating income increased.",
         "Operating profit increased."),
        ("Capital expenditure increased.",
         "Capital spending increased."),
    ],
)
def test_metric_synonyms(claim, evidence):

    assert check_metric_alignment(
        claim, evidence
    )["aligned"]


def test_no_recognized_metrics():

    result = check_metric_alignment(
        "Demand increased.",
        "Demand increased.",
    )

    assert result["aligned"]
    assert not result["applicable"]


@pytest.mark.parametrize(
    "first,second",
    [
        ("Revenue was $500 million.",
         "Revenue was $0.5 billion."),

        ("Revenue was $25.8 billion.",
         "Revenue was $25,800 million."),

        ("Margin improved by 100 bps.",
         "Margin improved by 1 percentage point."),

        ("Revenue increased by 14%.",
         "Revenue increased by 14 percent."),

        ("Revenue increased in FY2025.",
         "Revenue increased in fiscal year 2025."),
    ],
)
def test_equivalent_normalization(first, second):

    assert normalize_financial_text(
        first
    ) == normalize_financial_text(second)


@pytest.mark.parametrize(
    "first,second",
    [
        ("Revenue was $5 million.",
         "Revenue was $5 billion."),

        ("Revenue increased by 1%.",
         "Revenue increased by 100 bps."),

        ("Revenue was USD 5 billion.",
         "Revenue was EUR 5 billion."),

        ("Revenue increased in FY2024.",
         "Revenue increased in FY2025."),
    ],
)
def test_preserve_financial_differences(first, second):

    assert normalize_financial_text(
        first
    ) != normalize_financial_text(second)


def test_adapter_normalizes_both_inputs():

    class FakeEngine:

        model_name = "mock-nli"

        def predict(self, pairs):

            return pairs

    adapter = FinancialNLIAdapter(FakeEngine())

    result = adapter.predict([
        (
            "Revenue was $500 million.",
            "Revenue was $0.5 billion.",
        )
    ])

    assert result[0][0] == result[0][1]


def test_combined_verifier_blocks_wrong_metric():

    class OverconfidentSemanticVerifier:

        engine = SimpleNamespace(
            model_name="mock-nli"
        )

        def verify(self, claims, evidence_registry):

            return SimpleNamespace(
                latency_ms=1.0,
                results=[
                    SimpleNamespace(
                        claim=claim.claim,
                        evidence_ids=claim.evidence_ids,
                        status=VerificationStatus.SUPPORTED,
                        supporting_evidence_ids=claim.evidence_ids,
                    )
                    for claim in claims
                ],
            )

    verifier = CombinedFinancialVerifier(
        OverconfidentSemanticVerifier()
    )

    report = verifier.verify(
        [
            SimpleNamespace(
                claim="Revenue was $5 billion.",
                evidence_ids=["E001"],
            )
        ],
        {
            "E001": "Operating profit was $5 billion."
        },
    )

    assert report.accepted_claims == 0
    assert report.withheld_claims == 1
    assert not report.verification_failed
