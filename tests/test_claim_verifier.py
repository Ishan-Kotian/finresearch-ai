import pytest

from types import SimpleNamespace

from verification.schemas import (
    NLIPrediction,
    EvidenceVerification,
    VerificationStatus,
)

from verification.claim_verifier import (
    classify_claim,
    FinancialClaimVerifier,
)


def prediction(
    entailment=0.95,
    neutral=0.03,
    contradiction=0.02,
    truncated=False,
):

    scores = {
        "entailment": entailment,
        "neutral": neutral,
        "contradiction": contradiction,
    }

    return NLIPrediction(
        label=max(scores, key=scores.get),
        **scores,
        truncated=truncated,
    )


def evidence(evidence_id, pred):

    return EvidenceVerification(
        evidence_id=evidence_id,
        prediction=pred,
    )


def test_supported():

    status, support, _ = classify_claim([
        evidence("E001", prediction())
    ])

    assert status == VerificationStatus.SUPPORTED

    assert support == ["E001"]


def test_contradicted():

    status, _, contradictions = classify_claim([
        evidence(
            "E001",
            prediction(0.01, 0.02, 0.97),
        )
    ])

    assert status == VerificationStatus.CONTRADICTED

    assert contradictions == ["E001"]


def test_unsupported():

    status, _, _ = classify_claim([
        evidence(
            "E001",
            prediction(0.03, 0.95, 0.02),
        )
    ])

    assert status == VerificationStatus.UNSUPPORTED


def test_uncertain():

    status, _, _ = classify_claim([
        evidence(
            "E001",
            prediction(0.55, 0.35, 0.10),
        )
    ])

    assert status == VerificationStatus.UNCERTAIN


def test_conflicting():

    status, _, _ = classify_claim([

        evidence("E001", prediction()),

        evidence(
            "E002",
            prediction(0.01, 0.02, 0.97),
        ),
    ])

    assert status == VerificationStatus.CONFLICTING


def test_weaker_citation_does_not_veto_support():

    status, support, _ = classify_claim([
        evidence("E001", prediction(0.98, 0.02, 0.0)),
        evidence("E004", prediction(0.74, 0.26, 0.0)),
    ])

    assert status == VerificationStatus.SUPPORTED

    assert support == ["E001"]


def test_truncated_evidence():

    status, _, _ = classify_claim([
        evidence(
            "E001",
            prediction(truncated=True),
        )
    ])

    assert status == VerificationStatus.UNCERTAIN


class FakeNLIEngine:

    model_name = "mock-nli"

    def predict(self, pairs):

        return [
            prediction()
            for _ in pairs
        ]


def test_verification_report():

    verifier = FinancialClaimVerifier(
        FakeNLIEngine()
    )

    claims = [
        SimpleNamespace(
            claim="Revenue increased.",
            evidence_ids=["E001"],
        )
    ]

    report = verifier.verify(
        claims,
        {"E001": "Revenue increased."},
    )

    assert report.total_claims == 1

    assert report.supported_claims == 1

    assert report.support_rate == 1.0


def test_empty_claims():

    verifier = FinancialClaimVerifier(
        FakeNLIEngine()
    )

    report = verifier.verify([], {})

    assert report.total_claims == 0

    assert report.support_rate == 0.0


def test_unknown_citation():

    verifier = FinancialClaimVerifier(
        FakeNLIEngine()
    )

    with pytest.raises(ValueError):

        verifier.verify(
            [
                SimpleNamespace(
                    claim="Revenue increased.",
                    evidence_ids=["E999"],
                )
            ],
            {},
        )


def test_missing_citations():

    verifier = FinancialClaimVerifier(
        FakeNLIEngine()
    )

    with pytest.raises(ValueError):

        verifier.verify(
            [
                SimpleNamespace(
                    claim="Revenue increased.",
                    evidence_ids=[],
                )
            ],
            {},
        )


def test_multiple_evidence():

    verifier = FinancialClaimVerifier(
        FakeNLIEngine()
    )

    report = verifier.verify(

        [
            SimpleNamespace(
                claim="Revenue increased.",
                evidence_ids=["E001", "E002"],
            )
        ],

        {
            "E001": "Revenue increased.",
            "E002": "Revenue grew.",
        },
    )

    assert report.total_evidence_pairs == 2

    assert report.supported_claims == 1
