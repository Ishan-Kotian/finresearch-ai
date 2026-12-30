SUPERVISOR_VERSION = "1.0.0"

# Used when the question names no period.
DEFAULT_MARKET_WINDOW_DAYS = 365
# Warn when "FY2025" ends this many days apart at two companies.
FISCAL_YEAR_GAP_WARNING_DAYS = 100

DEFAULT_NEWS_WINDOW_DAYS = 90

# Long enough to include one annual report.
DEFAULT_DISCLOSURE_WINDOW_DAYS = 400

# No new specialist task starts after this many seconds.
# A task already running is allowed to finish.
SUPERVISOR_TIME_BUDGET_SECONDS = 900

SUPERVISOR_MAX_TASKS = 20

# Specialists load local models, so tasks run one at a time by default.
SUPERVISOR_MAX_CONCURRENCY = 1

# Two specialists reporting the same metric for the same period
# may differ by rounding only.
CONFLICT_RELATIVE_TOLERANCE = "0.001"

NARRATIVE_MAX_FINDINGS = 30
NARRATIVE_MAX_OUTPUT_TOKENS = 600

SUPERVISOR_LIMITATIONS = (
    "Research support only. This is not investment advice.",
    "Covers five companies and locally ingested data. "
    "Missing evidence does not mean low risk or no news.",
    "The critic checks citations, scope, dates and conflicting "
    "numbers. It does not judge whether a disclosure is true.",
)
