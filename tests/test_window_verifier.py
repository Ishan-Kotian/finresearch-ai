import pytest

from verification.schemas import (
    NLILabel,
    NLIPrediction,
)

from verification.window_verifier import (
    FinancialWindowVerifier,
)

from verification.evidence_windows import (
    FinancialEvidenceWindowExtractor,
)


TEXT = (
    "Revenue increased by 20%. "
    "Demand remained strong. "
    "Operating income increased. "
    "Supply constraints continued."
)

CLAIM = "Revenue increased by 20%."


def prediction(e, n, c, truncated=False):

    scores = {
        "entailment": e,
        "neutral": n,
        "contradiction": c,
    }

    return NLIPrediction(
        label=NLILabel(max(scores, key=scores.get)),
        entailment=e,
        neutral=n,
        contradiction=c,
        truncated=truncated,
    )


SUPPORT = prediction(0.95, 0.04, 0.01)

NEUTRAL = prediction(0.02, 0.97, 0.01)

CONTRADICTION = prediction(0.01, 0.02, 0.97)

UNCERTAIN = prediction(0.55, 0.40, 0.05)

TRUNCATED = prediction(0.95, 0.04, 0.01, True)


class FakeNLI:

    def __init__(self, predictions):

        self.predictions = predictions

    def predict(self, pairs):

        return self.predictions


def run(predictions, **kwargs):

    verifier = FinancialWindowVerifier(
        engine=FakeNLI(predictions),
        extractor=FinancialEvidenceWindowExtractor(
            window_size=3,
            stride=1,
        ),
        **kwargs,
    )

    return verifier.verify(
        CLAIM,
        "E001",
        TEXT,
    )


@pytest.mark.parametrize(
    "predictions,expected",
    [
        ([SUPPORT, SUPPORT, SUPPORT], "supported"),
        ([NEUTRAL, SUPPORT, NEUTRAL], "supported"),
        ([CONTRADICTION, SUPPORT, NEUTRAL], "conflicting"),
        ([SUPPORT, CONTRADICTION, NEUTRAL], "conflicting"),
        ([NEUTRAL, NEUTRAL, NEUTRAL], "unsupported"),
        ([UNCERTAIN, UNCERTAIN, NEUTRAL], "uncertain"),
        ([TRUNCATED, SUPPORT, NEUTRAL], "uncertain"),
        ([NEUTRAL, TRUNCATED, NEUTRAL], "uncertain"),
        ([CONTRADICTION, NEUTRAL, NEUTRAL], "contradicted"),
    ],
)
def test_decision(predictions, expected):

    result = run(predictions)

    assert result.status.value == expected


def test_best_window():

    result = run([
        NEUTRAL,
        SUPPORT,
        NEUTRAL,
    ])

    assert result.best_window is not None

    assert result.best_window.window_id == "E001-W001"


def test_source_offsets():

    result = run([
        NEUTRAL,
        SUPPORT,
        NEUTRAL,
    ])

    for window in result.window_predictions:

        assert window.text == TEXT[
            window.start:window.end
        ]


def test_entailment_improvement():

    result = run([
        NEUTRAL,
        SUPPORT,
        NEUTRAL,
    ])

    assert result.entailment_improvement == pytest.approx(
        0.93
    )


def test_prediction_count_mismatch():

    with pytest.raises(RuntimeError):

        run([SUPPORT])


def test_truncated_window_count():

    result = run([
        NEUTRAL,
        TRUNCATED,
        NEUTRAL,
    ])

    assert result.truncated_windows == 1


def test_window_limit():

    result = run(
        [NEUTRAL, SUPPORT],
        max_windows=1,
    )

    assert result.status.value == "uncertain"


def test_invalid_threshold():

    with pytest.raises(ValueError):

        FinancialWindowVerifier(
            engine=FakeNLI([]),
            entailment_threshold=0.2,
        )


def test_invalid_window_limit():

    with pytest.raises(ValueError):

        FinancialWindowVerifier(
            engine=FakeNLI([]),
            max_windows=0,
        )


def test_empty_claim():

    verifier = FinancialWindowVerifier(
        engine=FakeNLI([])
    )

    with pytest.raises(ValueError):

        verifier.verify("", "E001", TEXT)


def test_empty_evidence():

    verifier = FinancialWindowVerifier(
        engine=FakeNLI([])
    )

    with pytest.raises(ValueError):

        verifier.verify(CLAIM, "E001", "")
