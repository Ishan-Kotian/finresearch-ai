from types import SimpleNamespace

import pytest

from verification.schemas import VerificationStatus
from verification.numeric_schemas import NumericStatus

from verification.combined_schemas import ClaimDecision

from verification.combined_verifier import (
    decide_claim,
    CombinedFinancialVerifier,
)


@pytest.mark.parametrize(
    "semantic,numeric,expected",
    [
        ("supported", "matched", "accepted"),
        ("supported", "not_applicable", "accepted"),
        ("supported", "partial", "withheld"),
        ("supported", "unmatched", "withheld"),
        ("contradicted", "matched", "rejected"),
        ("unsupported", "matched", "rejected"),
        ("uncertain", "matched", "withheld"),
        ("conflicting", "matched", "withheld"),
        ("contradicted", "not_applicable", "rejected"),
        ("unsupported", "unmatched", "rejected"),
    ],
)
def test_policy(semantic, numeric, expected):

    assert decide_claim(
        VerificationStatus(semantic),
        NumericStatus(numeric),
    ) == ClaimDecision(expected)


class FakeSemanticVerifier:

    engine = SimpleNamespace(
        model_name="mock-nli"
    )

    def __init__(
        self,
        status="supported",
        supporting_ids=None,
    ):

        self.status = VerificationStatus(status)

        self.supporting_ids = supporting_ids

    def verify(self, claims, evidence_registry):

        return SimpleNamespace(
            latency_ms=1.0,
            results=[
                SimpleNamespace(
                    claim=claim.claim,
                    evidence_ids=claim.evidence_ids,
                    status=self.status,
                    supporting_evidence_ids=(
                        claim.evidence_ids
                        if self.supporting_ids is None
                        else self.supporting_ids
                    ),
                )
                for claim in claims
            ],
        )


def make_claim(text, ids=None):

    return SimpleNamespace(
        claim=text,
        evidence_ids=ids or ["E001"],
    )


def test_accept_supported_claim():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [make_claim("Revenue was $5 billion.")],
        {"E001": "Revenue was $5 billion."},
    )

    assert report.accepted_claims == 1

    assert report.acceptance_rate == 1.0

    assert report.results[0].accepted_evidence_ids == [
        "E001"
    ]


def test_reject_wrong_metric():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier("unsupported")
    )

    report = verifier.verify(
        [make_claim("Profit was $5 billion.")],
        {"E001": "Revenue was $5 billion."},
    )

    assert report.rejected_claims == 1


def test_withhold_wrong_amount():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [make_claim("Revenue was $8 billion.")],
        {"E001": "Revenue was $5 billion."},
    )

    assert report.withheld_claims == 1


def test_prune_irrelevant_citations():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier(
            supporting_ids=["E001"]
        )
    )

    report = verifier.verify(
        [
            make_claim(
                "Revenue was $5 billion.",
                ["E001", "E002"],
            )
        ],
        {
            "E001": "Revenue was $5 billion.",
            "E002": "Demand increased.",
        },
    )

    assert report.results[0].accepted_evidence_ids == [
        "E001"
    ]


def test_disallow_unrelated_numeric_pooling():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier(
            supporting_ids=["E001"]
        )
    )

    report = verifier.verify(
        [
            make_claim(
                "Revenue was $5 billion in FY2025.",
                ["E001", "E002"],
            )
        ],
        {
            "E001": "Revenue was $5 billion.",
            "E002": "Fiscal year 2025.",
        },
    )

    assert report.withheld_claims == 1

    assert report.accepted_claims == 0


def test_non_numeric_claim():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [make_claim("Demand increased.")],
        {"E001": "Demand increased."},
    )

    assert report.accepted_claims == 1


def test_empty_report():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify([], {})

    assert report.total_claims == 0

    assert report.acceptance_rate is None


def test_unknown_citation_fails_closed():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [make_claim("Revenue increased.")],
        {},
    )

    assert report.verification_failed

    assert report.accepted_claims == 0

    assert report.withheld_claims == 1


def test_semantic_exception_fails_closed():

    class BrokenVerifier:

        def verify(self, claims, evidence_registry):

            raise RuntimeError("Model unavailable")

    verifier = CombinedFinancialVerifier(
        BrokenVerifier()
    )

    report = verifier.verify(
        [make_claim("Revenue increased.")],
        {"E001": "Revenue increased."},
    )

    assert report.verification_failed

    assert report.accepted_claims == 0

    assert report.withheld_claims == 1


def test_discard_prior_acceptances_on_error():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [
            make_claim("Revenue increased."),
            make_claim(
                "Profit increased.",
                ["E999"],
            ),
        ],
        {"E001": "Revenue increased."},
    )

    assert report.verification_failed

    assert report.accepted_claims == 0

    assert report.withheld_claims == 2


def test_no_supporting_passage():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier(
            supporting_ids=[]
        )
    )

    report = verifier.verify(
        [make_claim("Revenue increased.")],
        {"E001": "Revenue increased."},
    )

    assert report.withheld_claims == 1


def test_report_aggregation():

    verifier = CombinedFinancialVerifier(
        FakeSemanticVerifier()
    )

    report = verifier.verify(
        [
            make_claim("Revenue was $5 billion."),
            make_claim("Revenue was $9 billion."),
        ],
        {"E001": "Revenue was $5 billion."},
    )

    assert report.total_claims == 2

    assert report.accepted_claims == 1

    assert report.withheld_claims == 1

    assert report.acceptance_rate == 0.5
