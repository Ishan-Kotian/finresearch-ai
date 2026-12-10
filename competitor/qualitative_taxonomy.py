from enum import Enum


class CompetitiveDimension(str, Enum):

    COMPETITIVE_ADVANTAGES = "competitive_advantages"

    PRODUCT_DIFFERENTIATION = "product_differentiation"

    COMPETITOR_MENTIONS = "competitor_mentions"

    BUSINESS_STRATEGY = "business_strategy"

    GROWTH_OPPORTUNITIES = "growth_opportunities"

    COMPETITIVE_THREATS = "competitive_threats"

    BARRIERS_TO_ENTRY = "barriers_to_entry"

    ECOSYSTEM_STRENGTH = "ecosystem_strength"

    INNOVATION_STRATEGY = "innovation_strategy"

    BUSINESS_WEAKNESSES = "business_weaknesses"


class SWOTCategory(str, Enum):

    STRENGTH = "strength"

    WEAKNESS = "weakness"

    OPPORTUNITY = "opportunity"

    THREAT = "threat"


class QualitativeTaskStatus(str, Enum):

    EVIDENCE_AVAILABLE = "evidence_available"

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"

    BLOCKED = "blocked"

    FAILED = "failed"

    NOT_EXECUTED = "not_executed"


SWOT_MAPPING = {

    CompetitiveDimension.COMPETITIVE_ADVANTAGES:
        SWOTCategory.STRENGTH,

    CompetitiveDimension.BUSINESS_WEAKNESSES:
        SWOTCategory.WEAKNESS,

    CompetitiveDimension.GROWTH_OPPORTUNITIES:
        SWOTCategory.OPPORTUNITY,

    CompetitiveDimension.COMPETITIVE_THREATS:
        SWOTCategory.THREAT,
}


DEFAULT_DIMENSIONS = (

    CompetitiveDimension.COMPETITIVE_ADVANTAGES,

    CompetitiveDimension.PRODUCT_DIFFERENTIATION,

    CompetitiveDimension.BUSINESS_STRATEGY,

    CompetitiveDimension.COMPETITIVE_THREATS,
)
