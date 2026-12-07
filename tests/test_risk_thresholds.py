import pytest

from risk.taxonomy import (
    RiskCategory,
    RiskSeverity,
    RiskDirection,
    SEVERITY_ORDER,
)

from risk.thresholds import (
    THRESHOLDS,
    RiskThreshold,
    classify_risk,
    assess_metric,
)


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, "low"),
        (0.1999, "low"),
        (0.20, "moderate"),
        (0.3499, "moderate"),
        (0.35, "high"),
        (0.4999, "high"),
        (0.50, "critical"),
        (0.90, "critical"),
    ],
)
def test_volatility_thresholds(value, expected):

    result = assess_metric(
        "annualized_volatility",
        value,
    )

    assert result["severity"] == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.20, "low"),
        (0.1001, "low"),
        (0.10, "moderate"),
        (0.0001, "moderate"),
        (0.0, "high"),
        (-0.0999, "high"),
        (-0.10, "critical"),
        (-0.50, "critical"),
    ],
)
def test_growth_thresholds(value, expected):

    result = assess_metric(
        "revenue_growth",
        value,
    )

    assert result["severity"] == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        "invalid",
        True,
        -0.01,
    ],
)
def test_invalid_volatility(value):

    assert classify_risk(
        value,
        THRESHOLDS["annualized_volatility"],
    ) == RiskSeverity.UNASSESSED


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.01],
)
def test_invalid_drawdown(value):

    assert classify_risk(
        value,
        THRESHOLDS["drawdown_magnitude"],
    ) == RiskSeverity.UNASSESSED


def test_unknown_metric():

    with pytest.raises(KeyError):
        assess_metric("unknown", 0.5)


def test_invalid_threshold_order():

    with pytest.raises(ValueError):

        RiskThreshold(
            name="invalid",
            category=RiskCategory.MARKET,
            direction=RiskDirection.HIGHER_IS_WORSE,
            moderate=0.5,
            high=0.3,
            critical=0.1,
        )


def test_nonfinite_threshold():

    with pytest.raises(ValueError):

        RiskThreshold(
            name="invalid",
            category=RiskCategory.MARKET,
            direction=RiskDirection.HIGHER_IS_WORSE,
            moderate=0.1,
            high=0.2,
            critical=float("inf"),
        )


def test_unassessed_not_ranked():

    assert RiskSeverity.UNASSESSED not in SEVERITY_ORDER


def test_registry_size():

    assert len(THRESHOLDS) == 14


def test_registry_immutable():

    with pytest.raises(TypeError):
        THRESHOLDS["new_metric"] = None


@pytest.mark.parametrize(
    "name",
    list(THRESHOLDS),
)
def test_policy_boundaries(name):

    policy = THRESHOLDS[name]

    assert classify_risk(
        policy.moderate,
        policy,
    ) == RiskSeverity.MODERATE

    assert classify_risk(
        policy.high,
        policy,
    ) == RiskSeverity.HIGH

    assert classify_risk(
        policy.critical,
        policy,
    ) == RiskSeverity.CRITICAL
