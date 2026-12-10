from datetime import date
from decimal import Decimal

import pytest

from bs4 import BeautifulSoup

from segments.xbrl_parser import (
    parse_number,
    parse_filing,
)

from segments.calculations import (
    reconcile_revenue,
    concentration,
    growth,
    growth_contribution,
    operating_margin,
)

from segments.schemas import (
    DimensionalFact,
    SegmentRequest,
)

from segments.store import SegmentFactStore

from segments.engine import SegmentIntelligenceEngine


CONCEPT = (
    "us-gaap:"
    "RevenueFromContractWithCustomerExcludingAssessedTax"
)


@pytest.mark.parametrize(
    "text,attributes,expected",
    [
        ("100", "", "100"),
        ("100", 'scale="6"', "100000000"),
        ("100", 'sign="-"', "-100"),
        ("1,250", 'format="ixt:num-dot-decimal"', "1250"),
        ("1.250,5", 'format="ixt:num-comma-decimal"', "1250.5"),
        ("—", 'format="ixt:fixed-zero"', "0"),
    ],
)
def test_numeric_transformations(
    text,
    attributes,
    expected,
):

    soup = BeautifulSoup(
        f"<ix:nonfraction {attributes}>"
        f"{text}</ix:nonfraction>",
        "lxml",
    )

    assert parse_number(
        soup.find("ix:nonfraction")
    ) == Decimal(expected)


@pytest.mark.parametrize(
    "text,attributes",
    [
        ("NaN", ""),
        ("Infinity", ""),
        ("100", 'scale="100"'),
        ("100", 'format="unknown"'),
        ("100", 'sign="invalid"'),
        ("1,2,3", 'format="ixt:num-dot-decimal"'),
        ("—", ""),
    ],
)
def test_invalid_numeric_transformations(
    text,
    attributes,
):

    soup = BeautifulSoup(
        f"<ix:nonfraction {attributes}>"
        f"{text}</ix:nonfraction>",
        "lxml",
    )

    with pytest.raises(ValueError):

        parse_number(
            soup.find("ix:nonfraction")
        )


def test_revenue_reconciliation():

    result = reconcile_revenue(
        [6000000, 4000000],
        10000000,
    )

    assert result["reconciled"] is True

    assert result["difference"] == 0


def test_revenue_mismatch():

    result = reconcile_revenue(
        [6000000, 2000000],
        10000000,
    )

    assert result["reconciled"] is False


def test_concentration():

    result = concentration([60, 40])

    assert result["hhi"] == Decimal("0.52")

    assert result["largest_segment_share"] == Decimal("0.6")


def test_equal_segments():

    result = concentration([25, 25, 25, 25])

    assert result["hhi"] == Decimal("0.25")

    assert result["effective_segments"] == Decimal("4")


def test_single_segment():

    result = concentration([100])

    assert result["hhi"] == Decimal("1")


def test_growth():

    assert growth(120, 100) == Decimal("0.2")


def test_zero_growth_denominator():

    assert growth(100, 0) is None


def test_growth_contribution():

    assert growth_contribution(
        70, 50, 100
    ) == Decimal("0.2")


def test_operating_margin():

    assert operating_margin(
        25, 100
    ) == Decimal("0.25")


def make_fact(
    fact_id,
    value,
    dimensions,
    **overrides,
):

    arguments = {
        "ticker": "NVDA",
        "accession": "test-accession",
        "form": "10-K",
        "filing_date": date(2025, 2, 20),
        "source_url": (
            "https://www.sec.gov/Archives/test.htm"
        ),
        "document_sha256": "a" * 64,
        "fact_id": fact_id,
        "context_id": "C1",
        "concept": CONCEPT,
        "metric": "revenue",
        "dimensions": dimensions,
        "start_date": date(2024, 1, 1),
        "end_date": date(2024, 12, 31),
        "value": Decimal(str(value)),
    }

    arguments.update(overrides)

    return DimensionalFact(**arguments)


def make_request(**overrides):

    arguments = {
        "ticker": "NVDA",
        "axis": "test:SegmentAxis",
        "members": ["test:A", "test:B"],
        "start_date": date(2024, 1, 1),
        "end_date": date(2024, 12, 31),
        "as_of": date(2025, 3, 1),
    }

    arguments.update(overrides)

    return SegmentRequest(**arguments)


@pytest.fixture
def facts():

    return [
        make_fact("F1", 10000000, {}),
        make_fact(
            "F2",
            6000000,
            {"test:SegmentAxis": "test:A"},
        ),
        make_fact(
            "F3",
            4000000,
            {"test:SegmentAxis": "test:B"},
        ),
    ]


def test_engine_reconciliation(facts):

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["status"] == "partial"

    assert len(result["segments"]) == 2

    assert result["reconciliation"]["reconciled"]

    assert result["concentration"]["hhi"] == Decimal("0.52")


def test_missing_segment(facts):

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts[:2])
    ).analyze(make_request())

    assert result["status"] == "unavailable"

    assert result["segments"] == []


def test_cutoff(facts):

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(
        make_request(
            as_of=date(2025, 1, 1)
        )
    )

    assert result["status"] == "unavailable"


def test_conflicting_facts(facts):

    facts.append(
        make_fact(
            "F4",
            7000000,
            {"test:SegmentAxis": "test:A"},
        )
    )

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["status"] == "blocked"

    assert result["evidence"] == []


def test_cross_axis_exclusion(facts):

    facts.append(
        make_fact(
            "F4",
            9000000,
            {"test:GeographyAxis": "test:A"},
        )
    )

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["segments"][0]["revenue"] == 6000000


def test_multidimensional_exclusion(facts):

    facts.append(
        make_fact(
            "F4",
            9000000,
            {
                "test:SegmentAxis": "test:A",
                "test:GeographyAxis": "test:US",
            },
        )
    )

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["segments"][0]["revenue"] == 6000000


def test_no_cross_filing_mixing(facts):

    facts.append(
        make_fact(
            "F4",
            12000000,
            {},
            accession="later-filing",
            filing_date=date(2025, 2, 25),
        )
    )

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["status"] == "unavailable"


def test_reconciliation_blocks_publication(facts):

    facts[2].value = Decimal("2000000")

    result = SegmentIntelligenceEngine(
        SegmentFactStore(facts)
    ).analyze(make_request())

    assert result["status"] == "blocked"

    assert result["segments"] == []


def test_parse_inline_xbrl():

    content = b"""
    <html>
    <xbrli:context id="C1">
      <xbrli:entity>
        <xbrli:identifier>1045810</xbrli:identifier>
        <xbrli:segment>
          <xbrldi:explicitMember dimension="test:Axis">
            test:Member
          </xbrldi:explicitMember>
        </xbrli:segment>
      </xbrli:entity>
      <xbrli:period>
        <xbrli:startDate>2024-01-01</xbrli:startDate>
        <xbrli:endDate>2024-12-31</xbrli:endDate>
      </xbrli:period>
    </xbrli:context>
    <xbrli:unit id="USD">
      <xbrli:measure>iso4217:USD</xbrli:measure>
    </xbrli:unit>
    <ix:nonfraction
      name="us-gaap:Revenues"
      contextRef="C1"
      unitRef="USD"
      scale="6"
      decimals="-6">100</ix:nonfraction>
    </html>
    """

    facts, audit = parse_filing(
        content,
        ticker="NVDA",
        cik="0001045810",
        accession="test",
        form="10-K",
        filing_date=date(2025, 2, 20),
        source_url=(
            "https://www.sec.gov/Archives/test.htm"
        ),
    )

    assert len(facts) == 1

    assert facts[0].value == Decimal("100000000")

    assert facts[0].dimensions == {
        "test:Axis": "test:Member"
    }

    assert audit["dimensional_facts"] == 1
