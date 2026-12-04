from enum import Enum


class RiskCategory(str, Enum):

    LIQUIDITY = "liquidity"

    SOLVENCY = "solvency"

    PROFITABILITY = "profitability"

    CASH_FLOW = "cash_flow"

    GROWTH = "growth"

    MARKET = "market"

    TAIL_RISK = "tail_risk"

    OPERATIONAL = "operational"

    COMPETITIVE = "competitive"

    REGULATORY = "regulatory"

    SUPPLY_CHAIN = "supply_chain"

    TECHNOLOGY = "technology"


class RiskSeverity(str, Enum):

    LOW = "low"

    MODERATE = "moderate"

    HIGH = "high"

    CRITICAL = "critical"

    UNASSESSED = "unassessed"


class RiskEvidenceType(str, Enum):

    FINANCIAL = "financial"

    MARKET = "market"

    SEC = "sec"


class RiskStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"


class RiskDirection(str, Enum):

    HIGHER_IS_WORSE = "higher_is_worse"

    LOWER_IS_WORSE = "lower_is_worse"


CATEGORY_EVIDENCE_TYPES = {

    RiskCategory.LIQUIDITY:
        RiskEvidenceType.FINANCIAL,

    RiskCategory.SOLVENCY:
        RiskEvidenceType.FINANCIAL,

    RiskCategory.PROFITABILITY:
        RiskEvidenceType.FINANCIAL,

    RiskCategory.CASH_FLOW:
        RiskEvidenceType.FINANCIAL,

    RiskCategory.GROWTH:
        RiskEvidenceType.FINANCIAL,

    RiskCategory.MARKET:
        RiskEvidenceType.MARKET,

    RiskCategory.TAIL_RISK:
        RiskEvidenceType.MARKET,

    RiskCategory.OPERATIONAL:
        RiskEvidenceType.SEC,

    RiskCategory.COMPETITIVE:
        RiskEvidenceType.SEC,

    RiskCategory.REGULATORY:
        RiskEvidenceType.SEC,

    RiskCategory.SUPPLY_CHAIN:
        RiskEvidenceType.SEC,

    RiskCategory.TECHNOLOGY:
        RiskEvidenceType.SEC,
}


SEVERITY_ORDER = {
    RiskSeverity.LOW: 1,
    RiskSeverity.MODERATE: 2,
    RiskSeverity.HIGH: 3,
    RiskSeverity.CRITICAL: 4,
}
