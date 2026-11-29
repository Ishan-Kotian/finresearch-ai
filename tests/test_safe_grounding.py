import pytest

from evaluation.safe_grounding import (
    safe_ground_evidence_quote,
    extract_numeric_tokens,
    apply_approved_repairs,
)

from evaluation.evidence_grounding import (
    EvidenceGroundingError,
)


def test_exact_quote():

    result = safe_ground_evidence_quote(
        "Revenue increased by 15%",
        "Revenue increased by 15%.",
    )

    assert result.method == "exact"


def test_approved_investment_repair():

    passage = (
        "our i nvestment in technical "
        "infrastructure"
    )

    result = safe_ground_evidence_quote(
        "our investment in technical infrastructure",
        passage,
    )

    assert result.grounded_quote == passage

    assert result.corrected is True


def test_approved_businesses_repair():

    result = safe_ground_evidence_quote(
        "across our businesses",
        "across our businesse s",
    )

    assert result.corrected is True


def test_newline_normalization():

    passage = (
        "Revenue increased:\n"
        "• Advertising;\n"
        "• Cloud services."
    )

    quote = (
        "Revenue increased: "
        "• Advertising; "
        "• Cloud services."
    )

    result = safe_ground_evidence_quote(
        quote,
        passage,
    )

    assert result.grounded_quote == passage


@pytest.mark.parametrize(
    "quote,passage",
    [
        ("Revenue was 1000", "Revenue was 1 000"),
        ("Revenue was 1020", "Revenue was 10 20"),
        ("Revenue was 10.5", "Revenue was 10 .5"),
        ("Revenue was 20%", "Revenue was 10%"),
        ("The company was notable", "The company was not able"),
        ("The company will recover", "The company will re cover"),
    ],
)
def test_unsafe_changes_rejected(
    quote,
    passage,
):

    with pytest.raises(EvidenceGroundingError):

        safe_ground_evidence_quote(
            quote,
            passage,
        )


def test_financial_numbers():

    result = extract_numeric_tokens(
        "Revenue was $1,250.50 and grew 15%."
    )

    assert result == [
        "1,250.50",
        "15",
    ]


def test_approved_repair_boundaries():

    result = apply_approved_repairs(
        "our i nvestment increased"
    )

    assert result == (
        "our investment increased"
    )


def test_empty_quote():

    result = safe_ground_evidence_quote(
        "",
        "Financial evidence.",
    )

    assert result.method == "empty"


def test_ambiguous_quote_rejected():

    with pytest.raises(EvidenceGroundingError):

        safe_ground_evidence_quote(
            "Revenue",
            "Revenue increased. Revenue declined.",
        )


def test_original_offsets_preserved():

    passage = (
        "Alphabet increased its i nvestment "
        "in infrastructure."
    )

    result = safe_ground_evidence_quote(
        "investment in infrastructure",
        passage,
    )

    assert (
        passage[
            result.start_offset:result.end_offset
        ] == result.grounded_quote
    )
