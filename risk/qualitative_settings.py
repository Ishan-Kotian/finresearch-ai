from risk.taxonomy import RiskCategory


QUALITATIVE_RISK_VERSION = "1.0.0"

QUALITATIVE_CATEGORIES = frozenset({
    RiskCategory.OPERATIONAL,
    RiskCategory.COMPETITIVE,
    RiskCategory.REGULATORY,
    RiskCategory.SUPPLY_CHAIN,
    RiskCategory.TECHNOLOGY,
})

MAX_QUALITATIVE_TASKS = 25

DEFAULT_QUALITATIVE_TASKS = 5

MAX_CLAIMS_PER_TASK = 3

MAX_SOURCES_PER_CLAIM = 5

QUALITATIVE_TOP_K = 5

QUALITATIVE_LIMITATIONS = (
    "Disclosed risks are not necessarily realized events.",
    "No quantitative severity or probability is inferred.",
    "Missing disclosures do not imply absence of risk.",
    "Coverage is limited to the indexed SEC corpus.",
    "Automated claim verification is not human verification.",
    "Risk categories are research query topics.",
    "A filing may repeat disclosures from earlier periods.",
)
