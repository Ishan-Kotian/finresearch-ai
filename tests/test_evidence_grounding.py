import pytest

from evaluation.evidence_grounding import (
    ground_evidence_quote,
    EvidenceGroundingError,
    normalize_with_offsets,
)


def test_exact_match():

    passage = "Revenue increased by 15%."

    result = ground_evidence_quote(
        "increased by 15%",
        passage,
    )

    assert result.method == "exact"
    assert result.corrected is False

    assert (
        passage[
            result.start_offset:result.end_offset
        ] == result.grounded_quote
    )


def test_split_word_recovery():

    passage = (
        "our i nvestment in our technical "
        "infrastructure"
    )

    quote = (
        "our investment in our technical "
        "infrastructure"
    )

    result = ground_evidence_quote(
        quote,
        passage,
    )

    assert result.corrected is True

    assert result.method == (
        "whitespace_insensitive"
    )

    assert result.grounded_quote == passage


def test_newline_recovery():

    passage = (
        "including:\n"
        "• foreign exchange rates;\n"
        "• pricing changes;"
    )

    quote = (
        "including: "
        "• foreign exchange rates; "
        "• pricing changes;"
    )

    result = ground_evidence_quote(
        quote,
        passage,
    )

    assert result.method == (
        "normalized_whitespace"
    )

    assert result.grounded_quote == passage


def test_tab_recovery():

    passage = "Revenue\tincreased"

    result = ground_evidence_quote(
        "Revenue increased",
        passage,
    )

    assert result.grounded_quote == passage


def test_repeated_spaces():

    passage = "Revenue   increased"

    result = ground_evidence_quote(
        "Revenue increased",
        passage,
    )

    assert result.corrected is True


def test_empty_quote():

    result = ground_evidence_quote(
        "",
        "Financial evidence.",
    )

    assert result.method == "empty"

    assert result.grounded_quote == ""


def test_whitespace_only_quote():

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            "   ",
            "Financial evidence.",
        )


def test_empty_passage():

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            "Revenue",
            "",
        )


@pytest.mark.parametrize(
    "quote,passage",
    [
        (
            "Revenue increased by 20%",
            "Revenue increased by 10%",
        ),
        (
            "Profit increased",
            "Revenue increased",
        ),
        (
            "Revenue decreased",
            "Revenue increased",
        ),
        (
            "Revenue increased.",
            "Revenue increased!",
        ),
    ],
)
def test_non_whitespace_changes_rejected(
    quote,
    passage,
):

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            quote,
            passage,
        )


def test_ambiguous_exact_match():

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            "Revenue",
            "Revenue increased. Revenue fell.",
        )


def test_ambiguous_normalized_match():

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            "net income",
            "net  income and net\tincome",
        )


def test_partial_word_rejected():

    with pytest.raises(EvidenceGroundingError):

        ground_evidence_quote(
            "in vest",
            "investment",
        )


def test_character_offsets():

    normalized, offsets = (
        normalize_with_offsets(
            "i nvest",
            remove_whitespace=True,
        )
    )

    assert normalized == "invest"

    assert offsets == [0, 2, 3, 4, 5, 6]


def test_unicode_whitespace():

    passage = "Revenue\u00a0increased"

    result = ground_evidence_quote(
        "Revenue increased",
        passage,
    )

    assert result.grounded_quote == passage
