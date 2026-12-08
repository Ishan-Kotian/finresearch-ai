from enum import Enum


class Industry(str, Enum):

    SEMICONDUCTORS = "semiconductors"

    ENTERPRISE_SOFTWARE = "enterprise_software"

    INTERNET_SERVICES = "internet_services"

    CONSUMER_TECHNOLOGY = "consumer_technology"


class BusinessDomain(str, Enum):

    AI_INFRASTRUCTURE = "ai_infrastructure"

    DATA_CENTER = "data_center"

    GPU = "gpu"

    CPU = "cpu"

    CLOUD = "cloud"

    AI_SOFTWARE = "ai_software"

    ENTERPRISE_SOFTWARE = "enterprise_software"

    ADVERTISING = "advertising"

    SEARCH = "search"

    CONSUMER_DEVICES = "consumer_devices"

    OPERATING_SYSTEMS = "operating_systems"

    GAMING = "gaming"

    DIGITAL_SERVICES = "digital_services"

    CUSTOM_SILICON = "custom_silicon"

    EMBEDDED_COMPUTING = "embedded_computing"


class RelationshipType(str, Enum):

    DIRECT = "direct"

    PARTIAL = "partial"

    ECOSYSTEM = "ecosystem"

    CROSS_INDUSTRY = "cross_industry"


class CompetitorStatus(str, Enum):

    SUCCESS = "success"

    PARTIAL = "partial"

    UNAVAILABLE = "unavailable"

    BLOCKED = "blocked"

    FAILED = "failed"


class ComparisonDomain(str, Enum):

    FINANCIAL = "financial"

    MARKET = "market"

    QUALITATIVE = "qualitative"

    SEGMENT = "segment"


class RankingDirection(str, Enum):

    HIGHER = "higher"

    LOWER = "lower"

    NONE = "none"
