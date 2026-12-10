from datetime import date
from decimal import Decimal

import pytest

from segments.schemas import DimensionalFact

from segments.store import SegmentFactStore

from segments.taxonomy import (
    SegmentMember,
    SegmentTaxonomy,
    SegmentType,
    TaxonomyRegistry,
)

from segments.historical_schemas import (
    HistoricalSegmentRequest,
)

from segments.historical_engine import (
    HistoricalSegmentEngine,
)


CONCEPT = (
    "RevenueFromContractWithCustomerExcludingAssessedTax"
)

AXIS = "test:BusinessSegmentsAxis"

ACCESSION = "synthetic-filing"

SOURCE = "https://www.sec.gov/Archives/test.htm"

FILED = date(2026, 2, 20)


def make_request(**overrides):

    arguments = {
        "ticker": "NVDA",
        "segment_type": SegmentType.OPERATING,
        "prior_start": date(2024, 1, 1),
        "prior_end": date(2024, 12, 31),
        "current_start": date(2025, 1, 1),
        "current_end": date(2025, 12, 31),
        "as_of": date(2026, 3, 1),
    }

    arguments.update(overrides)

    return HistoricalSegmentRequest(**arguments)


def make_taxonomy(**overrides):

    arguments = {
        "taxonomy_id": "synthetic-v1",
        "ticker": "NVDA",
        "segment_type": SegmentType.OPERATING,
        "axis": AXIS,
        "revenue_concept": CONCEPT,
        "reporting_definition_id": "synthetic-definition",
        "members": (
            SegmentMember(
                raw_member="test:DataCenter",
                canonical_id="data_center",
                display_name="Data center",
            ),
            SegmentMember(
                raw_member="test:Client",
                canonical_id="client",
                display_name="Client",
            ),
        ),
        "effective_start": date(2024, 1, 1),
        "available_date": FILED,
        "source_accession": ACCESSION,
        "source_url": SOURCE,
        "review_status": "reviewed",
    }

    arguments.update(overrides)

    return SegmentTaxonomy(**arguments)


def make_fact(
    year,
    member,
    value,
    **overrides,
):

    dimensions = (
        {AXIS: member}
        if member is not None
        else {}
    )

    arguments = {
        "ticker": "NVDA",
        "accession": ACCESSION,
        "form": "10-K",
        "filing_date": FILED,
        "source_url": SOURCE,
        "document_sha256": "a" * 64,
        "fact_id": f"{year}:{member}",
        "context_id": f"context:{year}:{member}",
        "concept": "us-gaap:" + CONCEPT,
        "metric": "revenue",
        "dimensions": dimensions,
        "start_date": date(year, 1, 1),
        "end_date": date(year, 12, 31),
        "value": Decimal(str(value)),
    }

    arguments.update(overrides)

    return DimensionalFact(**arguments)


@pytest.fixture
def facts():

    return [
        make_fact(2024, None, 10000000),
        make_fact(2024, "test:DataCenter", 6000000),
        make_fact(2024, "test:Client", 4000000),
        make_fact(2025, None, 12500000),
        make_fact(2025, "test:DataCenter", 8000000),
        make_fact(2025, "test:Client", 4500000),
    ]


def analyze(facts, taxonomy=None, request=None):

    registry = TaxonomyRegistry(
        taxonomies=(
            taxonomy
            if taxonomy is not None
            else make_taxonomy(),
        )
    )

    return HistoricalSegmentEngine(
        store=SegmentFactStore(facts),
        registry=registry,
    ).analyze(
        request if request is not None else make_request()
    )


def test_historical_growth(facts):

    result = analyze(facts)

    assert result["status"] == "partial"

    assert result["consolidated_growth"] == Decimal("0.25")

    assert result["explained_growth"] == Decimal("0.25")

    assert result["unexplained_growth"] == 0


def test_growth_contributions(facts):

    result = analyze(facts)

    rows = {
        row["canonical_id"]: row
        for row in result["segments"]
    }

    assert Decimal(
        rows["data_center"]["growth_contribution"]
    ) == Decimal("0.2")

    assert Decimal(
        rows["client"]["growth_contribution"]
    ) == Decimal("0.05")


def test_concentration_change(facts):

    result = analyze(facts)

    concentration = result["concentration"]

    assert Decimal(
        concentration["prior_hhi"]
    ) == Decimal("0.52")

    assert Decimal(
        concentration["current_hhi"]
    ) == Decimal("0.5392")


def test_evidence_same_filing(facts):

    result = analyze(facts)

    assert len(result["evidence"]) == 6

    assert {
        item["accession"]
        for item in result["evidence"]
    } == {ACCESSION}


def test_future_taxonomy_blocked(facts):

    result = analyze(
        facts,
        taxonomy=make_taxonomy(
            available_date=date(2027, 1, 1)
        ),
    )

    assert result["status"] == "blocked"

    assert result["segments"] == []


def test_unreviewed_taxonomy_blocked(facts):

    result = analyze(
        facts,
        taxonomy=make_taxonomy(
            review_status="unreviewed"
        ),
    )

    assert result["status"] == "blocked"


def test_missing_historical_fact(facts):

    result = analyze(facts[1:])

    assert result["status"] == "unavailable"

    assert result["segments"] == []


def test_reconciliation_failure(facts):

    facts[1].value = Decimal("3000000")

    result = analyze(facts)

    assert result["status"] == "blocked"


def test_different_filing_blocked(facts):

    for fact in facts[:3]:

        fact.accession = "older-filing"

    result = analyze(facts)

    assert result["status"] == "unavailable"


def test_document_hash_conflict(facts):

    facts[0].document_sha256 = "b" * 64

    result = analyze(facts)

    assert result["status"] == "blocked"


def test_taxonomy_source_mismatch(facts):

    result = analyze(
        facts,
        taxonomy=make_taxonomy(
            source_accession="different-filing"
        ),
    )

    assert result["status"] == "blocked"


def test_missing_profitability(facts):

    result = analyze(facts)

    assert all(
        row["margin_change"] is None
        for row in result["segments"]
    )


def test_invalid_period_order():

    with pytest.raises(ValueError):

        make_request(
            prior_end=date(2026, 1, 1)
        )


def test_future_financial_period():

    with pytest.raises(ValueError):

        make_request(
            as_of=date(2025, 1, 1)
        )


def test_duplicate_taxonomy_ids():

    with pytest.raises(ValueError):

        TaxonomyRegistry(
            taxonomies=(
                make_taxonomy(),
                make_taxonomy(),
            )
        )


def test_duplicate_canonical_members():

    with pytest.raises(ValueError):

        make_taxonomy(
            members=(
                SegmentMember(
                    raw_member="test:A",
                    canonical_id="same",
                    display_name="A",
                ),
                SegmentMember(
                    raw_member="test:B",
                    canonical_id="same",
                    display_name="B",
                ),
            )
        )


def test_invalid_source_url():

    with pytest.raises(ValueError):

        make_taxonomy(
            source_url="https://example.com/test"
        )


def test_ambiguous_taxonomy(facts):

    registry = TaxonomyRegistry(
        taxonomies=(
            make_taxonomy(),
            make_taxonomy(
                taxonomy_id="synthetic-v2"
            ),
        )
    )

    result = HistoricalSegmentEngine(
        SegmentFactStore(facts),
        registry,
    ).analyze(make_request())

    assert result["status"] == "blocked"


def test_reporting_definition_change(facts):

    registry = TaxonomyRegistry(
        taxonomies=(
            make_taxonomy(
                effective_end=date(2024, 12, 31)
            ),
            make_taxonomy(
                taxonomy_id="synthetic-v2",
                effective_start=date(2025, 1, 1),
                reporting_definition_id="new-definition",
            ),
        )
    )

    result = HistoricalSegmentEngine(
        SegmentFactStore(facts),
        registry,
    ).analyze(make_request())

    assert result["status"] == "blocked"


def test_segment_membership_change(facts):

    registry = TaxonomyRegistry(
        taxonomies=(
            make_taxonomy(
                effective_end=date(2024, 12, 31)
            ),
            make_taxonomy(
                taxonomy_id="synthetic-v2",
                effective_start=date(2025, 1, 1),
                members=(
                    SegmentMember(
                        raw_member="test:NewBusiness",
                        canonical_id="new_business",
                        display_name="New business",
                    ),
                ),
            ),
        )
    )

    result = HistoricalSegmentEngine(
        SegmentFactStore(facts),
        registry,
    ).analyze(make_request())

    assert result["status"] == "blocked"
