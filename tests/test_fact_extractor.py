from decimal import Decimal

import pytest

from verification.fact_extractor import (
    FinancialFactExtractor,
)

from verification.fact_schemas import (
    GrowthDirection,
)


@pytest.fixture
def extractor():

    return FinancialFactExtractor()


@pytest.mark.parametrize(
    "text,metric,value",
    [
        (
            "Revenue was $5 billion.",
            "revenue",
            "5000000000",
        ),
        (
            "Net sales were $500 million.",
            "revenue",
            "500000000",
        ),
        (
            "Operating profit was $8 billion.",
            "operating_income",
            "8000000000",
        ),
        (
            "Gross margin was 45%.",
            "gross_margin",
            "45",
        ),
        (
            "Capital expenditure was $2 billion.",
            "capital_expenditure",
            "2000000000",
        ),
        (
            "Operating cash flow was $0.5 billion.",
            "operating_cash_flow",
            "500000000",
        ),
    ],
)
def test_metric_value_binding(
    extractor,
    text,
    metric,
    value,
):

    result = extractor.extract(text)

    assert len(result.facts) == 1

    assert result.facts[0].metric == metric

    assert result.facts[0].value == Decimal(value)


def test_multiple_metrics(extractor):

    result = extractor.extract(
        "Revenue was $30 billion and "
        "operating income was $18 billion."
    )

    assert len(result.facts) == 2

    facts = {
        fact.metric: fact.value
        for fact in result.facts
    }

    assert facts["revenue"] == Decimal(
        "30000000000"
    )

    assert facts["operating_income"] == Decimal(
        "18000000000"
    )


def test_fiscal_year(extractor):

    result = extractor.extract(
        "Revenue was $5 billion in FY2025."
    )

    assert result.facts[0].fiscal_year == 2025


def test_quarter(extractor):

    result = extractor.extract(
        "Revenue was $5 billion in Q3."
    )

    assert result.facts[0].quarter == 3


@pytest.mark.parametrize(
    "text,direction",
    [
        (
            "Revenue increased by 10%.",
            GrowthDirection.INCREASE,
        ),
        (
            "Revenue declined by 10%.",
            GrowthDirection.DECREASE,
        ),
        (
            "Gross margin remained flat at 40%.",
            GrowthDirection.UNCHANGED,
        ),
    ],
)
def test_direction(extractor, text, direction):

    result = extractor.extract(text)

    assert result.facts[0].direction == direction


def test_multiple_periods_ambiguous(extractor):

    result = extractor.extract(
        "Revenue was $5 billion in FY2024 "
        "and $8 billion in FY2025."
    )

    assert result.facts == []

    assert result.unresolved_values


def test_no_cross_sentence_binding(extractor):

    result = extractor.extract(
        "Revenue increased. "
        "The amount was $5 billion."
    )

    assert result.facts == []

    assert result.unresolved_values


def test_respectively_ambiguous(extractor):

    result = extractor.extract(
        "Revenue and operating income were "
        "$5 billion and $2 billion, respectively."
    )

    assert result.facts == []

    assert result.unresolved_values


def test_company_metadata(extractor):

    result = extractor.extract(
        "Revenue was $5 billion.",
        company="NVDA",
        evidence_id="E001",
    )

    assert result.facts[0].company == "NVDA"

    assert result.facts[0].evidence_id == "E001"


def test_empty_text(extractor):

    result = extractor.extract("")

    assert result.facts == []

    assert result.unresolved_values == []


def test_non_numeric_text(extractor):

    result = extractor.extract(
        "Demand increased significantly."
    )

    assert result.facts == []


def test_invalid_input(extractor):

    with pytest.raises(TypeError):

        extractor.extract(None)
