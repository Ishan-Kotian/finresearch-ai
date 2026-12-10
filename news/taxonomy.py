from enum import Enum


class NewsSourceType(str, Enum):

    SEC = "sec"

    CORPORATE = "corporate"

    RSS = "rss"

    NEWS_API = "news_api"


class NewsEventType(str, Enum):

    EARNINGS = "earnings"

    GUIDANCE = "guidance"

    ACQUISITION = "acquisition"

    PARTNERSHIP = "partnership"

    PRODUCT_LAUNCH = "product_launch"

    TECHNOLOGY = "technology"

    REGULATORY = "regulatory"

    LITIGATION = "litigation"

    MANAGEMENT_CHANGE = "management_change"

    RESTRUCTURING = "restructuring"

    SUPPLY_CHAIN = "supply_chain"

    CAPITAL_ALLOCATION = "capital_allocation"

    FINANCING = "financing"

    CREDIT_RISK = "credit_risk"

    COMPETITION = "competition"

    CYBERSECURITY = "cybersecurity"

    MACROECONOMIC = "macroeconomic"

    OTHER = "other"


class NewsSentiment(str, Enum):

    POSITIVE = "positive"

    NEGATIVE = "negative"

    NEUTRAL = "neutral"

    UNASSESSED = "unassessed"


class NewsStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"


class ContentRights(str, Enum):

    METADATA_ONLY = "metadata_only"

    LICENSED = "licensed"

    UNKNOWN = "unknown"


class TimestampPrecision(str, Enum):

    EXACT = "exact"

    DATE_ONLY = "date_only"


class AvailabilityPolicy(str, Enum):

    SOURCE_PUBLICATION = "source_publication"

    LOCAL_INGESTION = "local_ingestion"
