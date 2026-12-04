from datetime import date

import pytest

from pydantic import ValidationError

from risk.schemas import (
    RiskResearchRequest,
    RiskEvidence,
    RiskIndicator,
    RiskCoverage,
    RiskAssessmentResponse,
)


def request(**overrides):

    values = {
        "question": "Analyze NVDA market risk",
        "tickers": ["NVDA"],
        "start_date": date(2025, 1, 1),
        "end_date": date(2025, 12, 31),
        "as_of": date(2026, 11, 4),
        "categories": ["market"],
    }

    values.update(overrides)

    return RiskResearchRequest(**values)


def evidence(**overrides):

    values = {
        "evidence_id": "E001",
        "ticker": "NVDA",
        "source_type": "market",
        "source_name": "validated_market_prices",
        "observation_date": date(2025, 12, 31),
    }

    values.update(overrides)

    return RiskEvidence(**values)


def indicator(**overrides):

    values = {
        "indicator_id": "R001",
        "ticker": "NVDA",
        "category": "market",
        "name": "annualized_volatility",
        "value": 0.42,
        "unit": "ratio",
        "severity": "high",
        "rationale": "Development threshold exceeded",
        "evidence_ids": ["E001"],
    }

    values.update(overrides)

    return RiskIndicator(**values)


def response(**overrides):

    values = {
        "request": request(),
        "status": "success",
        "indicators": [indicator()],
        "evidence": [evidence()],
        "coverage": RiskCoverage(
            requested=1,
            assessed=1,
            unassessed=0,
            coverage_ratio=1.0,
        ),
    }

    values.update(overrides)

    return RiskAssessmentResponse(**values)


def test_valid_response():

    result = response()

    assert result.status.value == "success"

    assert result.coverage.coverage_ratio == 1.0


def test_normalized_ticker():

    assert request(
        tickers=[" nvda "]
    ).tickers == ["NVDA"]


@pytest.mark.parametrize(
    "tickers",
    [
        [],
        ["NVDA", "nvda"],
        ["UNKNOWN"],
    ],
)
def test_invalid_tickers(tickers):

    with pytest.raises(ValidationError):
        request(tickers=tickers)


def test_future_period():

    with pytest.raises(ValidationError):

        request(
            end_date=date(2027, 1, 1)
        )


def test_reversed_period():

    with pytest.raises(ValidationError):

        request(
            start_date=date(2026, 1, 1)
        )


def test_future_fiscal_year():

    with pytest.raises(ValidationError):
        request(fiscal_year=2027)


def test_duplicate_categories():

    with pytest.raises(ValidationError):

        request(
            categories=["market", "market"]
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_indicator(value):

    with pytest.raises(ValidationError):
        indicator(value=value)


def test_missing_quantitative_value():

    with pytest.raises(ValidationError):
        indicator(value=None)


def test_classification_without_evidence():

    with pytest.raises(ValidationError):
        indicator(evidence_ids=[])


def test_duplicate_evidence_references():

    with pytest.raises(ValidationError):

        indicator(
            evidence_ids=["E001", "E001"]
        )


def test_unknown_evidence_reference():

    with pytest.raises(ValidationError):

        response(
            indicators=[
                indicator(evidence_ids=["UNKNOWN"])
            ]
        )


def test_unauthorized_evidence():

    with pytest.raises(ValidationError):

        response(
            evidence=[evidence(ticker="AMD")]
        )


def test_cross_company_evidence():

    with pytest.raises(ValidationError):

        response(
            request=request(
                tickers=["NVDA", "AMD"]
            ),
            evidence=[evidence(ticker="AMD")],
        )


def test_future_observation():

    with pytest.raises(ValidationError):

        response(
            evidence=[
                evidence(
                    observation_date=date(2027, 1, 1)
                )
            ]
        )


def test_future_availability():

    with pytest.raises(ValidationError):

        response(
            evidence=[
                evidence(
                    available_date=date(2027, 1, 1)
                )
            ]
        )


def test_duplicate_evidence_ids():

    with pytest.raises(ValidationError):

        response(
            evidence=[evidence(), evidence()]
        )


def test_duplicate_indicator_ids():

    with pytest.raises(ValidationError):

        response(
            indicators=[indicator(), indicator()]
        )


def test_wrong_evidence_source():

    with pytest.raises(ValidationError):

        response(
            evidence=[
                evidence(
                    source_type="financial",
                    available_date=date(2026, 2, 1),
                )
            ]
        )


def test_missing_financial_availability():

    with pytest.raises(ValidationError):

        response(
            evidence=[
                evidence(source_type="financial")
            ]
        )


def test_invalid_coverage_counts():

    with pytest.raises(ValidationError):

        RiskCoverage(
            requested=2,
            assessed=1,
            unassessed=0,
            coverage_ratio=0.5,
        )


def test_invalid_coverage_ratio():

    with pytest.raises(ValidationError):

        RiskCoverage(
            requested=2,
            assessed=1,
            unassessed=1,
            coverage_ratio=1.0,
        )


def test_false_success():

    with pytest.raises(ValidationError):

        response(
            indicators=[],
            evidence=[],
            coverage=RiskCoverage(
                requested=1,
                assessed=0,
                unassessed=1,
                coverage_ratio=0.0,
            ),
        )


def test_valid_partial():

    result = response(
        status="partial",
        indicators=[
            indicator(
                value=None,
                severity="unassessed",
                evidence_ids=[],
            )
        ],
        evidence=[],
        coverage=RiskCoverage(
            requested=1,
            assessed=0,
            unassessed=1,
            coverage_ratio=0.0,
        ),
    )

    assert result.status.value == "partial"


def test_blocked_cannot_publish_risk():

    with pytest.raises(ValidationError):
        response(status="blocked")


def test_multiple_indicators_one_category():

    result = response(
        indicators=[
            indicator(),
            indicator(
                indicator_id="R002",
                name="drawdown_magnitude",
                value=0.25,
            ),
        ]
    )

    assert result.coverage.assessed == 1
