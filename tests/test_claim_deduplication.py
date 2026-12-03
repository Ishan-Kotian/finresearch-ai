import pytest

from research.rag_engine import ValidatedClaim

from research.claim_deduplication import (
    normalize_claim,
    deduplicate_claims,
)


def claim(text, ids=None):

    return ValidatedClaim(
        claim=text,
        evidence_ids=ids or ["E001"],
    )


def test_normalization():

    assert normalize_claim(
        "  Revenue   increased. "
    ) == "revenue increased"


def test_empty_list():

    assert deduplicate_claims([]) == []


def test_exact_duplicate():

    items = [
        claim("Revenue increased."),
        claim("Revenue increased."),
    ]

    assert len(
        deduplicate_claims(items)
    ) == 1


def test_case_and_whitespace():

    items = [
        claim("Revenue increased."),
        claim("REVENUE   INCREASED"),
    ]

    assert len(
        deduplicate_claims(items)
    ) == 1


def test_merge_citations():

    items = [
        claim(
            "Revenue increased.",
            ["E001"],
        ),
        claim(
            "Revenue increased.",
            ["E002"],
        ),
    ]

    result = deduplicate_claims(items)

    assert result[0].evidence_ids == [
        "E001", "E002"
    ]


def test_duplicate_citations_removed():

    items = [
        claim(
            "Revenue increased.",
            ["E001", "E002"],
        ),
        claim(
            "Revenue increased.",
            ["E002", "E003"],
        ),
    ]

    result = deduplicate_claims(items)

    assert result[0].evidence_ids == [
        "E001", "E002", "E003"
    ]


@pytest.mark.parametrize(
    "first,second",
    [
        (
            "Revenue increased by 14%.",
            "Revenue increased by 41%.",
        ),
        (
            "Revenue was $25.8 billion.",
            "Revenue was $34.6 billion.",
        ),
        (
            "Revenue increased in 2024.",
            "Revenue increased in 2025.",
        ),
        (
            "Revenue increased.",
            "Revenue decreased.",
        ),
        (
            "Revenue was $1.5 billion.",
            "Revenue was $15 billion.",
        ),
        (
            "Revenue was $5 million.",
            "Revenue was $5 billion.",
        ),
        (
            "Revenue increased by 5%.",
            "Revenue increased by 5 basis points.",
        ),
    ],
)
def test_financial_differences_preserved(
    first, second
):

    assert len(
        deduplicate_claims([
            claim(first),
            claim(second),
        ])
    ) == 2


def test_original_claim_not_modified():

    first = claim(
        "Revenue increased.",
        ["E001"],
    )

    second = claim(
        "Revenue increased.",
        ["E002"],
    )

    deduplicate_claims([first, second])

    assert first.evidence_ids == ["E001"]


def test_preserve_claim_order():

    items = [
        claim("Revenue increased."),
        claim("Margins declined."),
        claim("Revenue increased."),
        claim("Expenses increased."),
    ]

    result = deduplicate_claims(items)

    assert [
        item.claim for item in result
    ] == [
        "Revenue increased.",
        "Margins declined.",
        "Expenses increased.",
    ]
