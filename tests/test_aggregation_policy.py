import pytest

from verification.aggregation_policy import (
    aggregate_evidence,
)

from verification.schemas import (
    NLILabel,
    NLIPrediction,
    EvidenceVerification,
)


def evidence(eid, entailment, neutral,
             contradiction, truncated=False):

    scores = {
        "entailment": entailment,
        "neutral": neutral,
        "contradiction": contradiction,
    }

    label = max(scores, key=scores.get)

    return EvidenceVerification(
        evidence_id=eid,
        prediction=NLIPrediction(
            label=NLILabel(label),
            entailment=entailment,
            neutral=neutral,
            contradiction=contradiction,
            truncated=truncated,
        ),
    )


SUPPORT = evidence("E001", 0.95, 0.04, 0.01)

NEUTRAL = evidence("E002", 0.04, 0.95, 0.01)

CONTRADICTION = evidence("E003", 0.01, 0.04, 0.95)

UNCERTAIN = evidence("E004", 0.65, 0.30, 0.05)

TRUNCATED = evidence("E005", 0.95, 0.04, 0.01, True)


@pytest.mark.parametrize(
    "results,expected",
    [
        ([SUPPORT], "supported"),
        ([SUPPORT, NEUTRAL], "supported"),
        ([SUPPORT, UNCERTAIN], "supported"),
        ([SUPPORT, CONTRADICTION], "conflicting"),
        ([CONTRADICTION], "contradicted"),
        ([NEUTRAL], "unsupported"),
        ([UNCERTAIN], "uncertain"),
        ([TRUNCATED], "uncertain"),
        ([SUPPORT, TRUNCATED], "uncertain"),
        ([NEUTRAL, UNCERTAIN], "uncertain"),
        ([CONTRADICTION, UNCERTAIN], "contradicted"),
        ([], "uncertain"),
    ],
)
def test_aggregation(results, expected):

    decision = aggregate_evidence(results)

    assert decision.status.value == expected


def test_supporting_citation_pruning():

    decision = aggregate_evidence(
        [SUPPORT, NEUTRAL, UNCERTAIN]
    )

    assert decision.supporting_evidence_ids == ["E001"]


def test_conflicting_citations():

    decision = aggregate_evidence(
        [SUPPORT, CONTRADICTION]
    )

    assert decision.supporting_evidence_ids == ["E001"]

    assert decision.contradicting_evidence_ids == ["E003"]


def test_truncated_evidence_not_supporting():

    decision = aggregate_evidence([TRUNCATED])

    assert decision.supporting_evidence_ids == []

    assert decision.truncated_evidence_ids == ["E005"]


@pytest.mark.parametrize("threshold", [-1, 0, 0.5, 1.5])
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        aggregate_evidence(
            [SUPPORT],
            entailment_threshold=threshold,
        )
