from types import SimpleNamespace

from research.adaptive_prompt import (
    choose_evidence_to_remove,
)


def evidence(ticker, rank):

    return SimpleNamespace(
        ticker=ticker,
        retrieval_rank=rank,
        evidence_id=f"E{rank:03d}",
    )


def test_empty_evidence():

    assert choose_evidence_to_remove([]) is None


def test_single_evidence():

    item = evidence("NVDA", 1)

    assert choose_evidence_to_remove(
        [item]
    ) == item


def test_lowest_rank_removed():

    items = [
        evidence("NVDA", 1),
        evidence("NVDA", 2),
        evidence("NVDA", 3),
    ]

    assert choose_evidence_to_remove(
        items
    ).evidence_id == "E003"


def test_company_coverage_preserved():

    items = [
        evidence("NVDA", 1),
        evidence("NVDA", 2),
        evidence("AMD", 3),
    ]

    assert choose_evidence_to_remove(
        items
    ).evidence_id == "E002"


def test_multiple_companies():

    items = [
        evidence("NVDA", 1),
        evidence("AMD", 2),
        evidence("NVDA", 3),
        evidence("AMD", 4),
    ]

    assert choose_evidence_to_remove(
        items
    ).evidence_id == "E004"


def test_all_companies_have_one_passage():

    items = [
        evidence("NVDA", 1),
        evidence("AMD", 2),
    ]

    assert choose_evidence_to_remove(
        items
    ).evidence_id == "E002"
