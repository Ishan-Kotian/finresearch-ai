from news.settings import NEWS_BRONZE_DIR

CORPORATE_VERSION = "1.0.0"

CORPORATE_NEWS_PATH = (
    NEWS_BRONZE_DIR / "corporate_news.jsonl"
)

FEED_REGISTRY_PATH = (
    NEWS_BRONZE_DIR / "corporate_feed_registry.json"
)

INGESTION_REPORT_PATH = (
    NEWS_BRONZE_DIR / "corporate_ingestion_report.json"
)

AUDIT_PATH = (
    NEWS_BRONZE_DIR / "corporate_news_audit.json"
)

REQUEST_TIMEOUT = (10, 30)

REQUEST_INTERVAL = 1.0

MAX_RESPONSE_BYTES = 5 * 1024 * 1024

MAX_FEEDS_PER_COMPANY = 5

MAX_ENTRIES_PER_FEED = 500

COMPANY_SOURCES = {
    "NVDA": {
        "name": "NVIDIA",
        "hosts": (
            "nvidianews.nvidia.com",
            "investor.nvidia.com",
        ),
        "pages": (
            "https://nvidianews.nvidia.com/",
            "https://investor.nvidia.com/",
        ),
        "candidates": (
            "https://nvidianews.nvidia.com/rss",
        ),
    },
    "MSFT": {
        "name": "Microsoft",
        "hosts": (
            "news.microsoft.com",
            "blogs.microsoft.com",
            "www.microsoft.com",
        ),
        "pages": (
            "https://news.microsoft.com/",
            "https://blogs.microsoft.com/",
        ),
        "candidates": (
            "https://blogs.microsoft.com/feed/",
        ),
    },
    "AAPL": {
        "name": "Apple",
        "hosts": (
            "www.apple.com",
            "apple.com",
        ),
        "pages": (
            "https://www.apple.com/newsroom/",
        ),
        "candidates": (
            "https://www.apple.com/newsroom/rss-feed.rss",
        ),
    },
    "GOOGL": {
        "name": "Alphabet",
        "hosts": (
            "abc.xyz",
            "blog.google",
        ),
        "pages": (
            "https://abc.xyz/investor/",
            "https://blog.google/",
        ),
        "candidates": (
            "https://blog.google/rss/",
        ),
    },
    "AMD": {
        "name": "AMD",
        "hosts": (
            "ir.amd.com",
            "www.amd.com",
        ),
        "pages": (
            "https://ir.amd.com/news-events/press-releases",
        ),
        "candidates": (
            "https://ir.amd.com/news-events/press-releases/rss",
        ),
    },
}

LIMITATIONS = [
    "RSS feeds are not exhaustive historical archives.",
    "Company association is based on the publisher.",
    "Publication timestamps are publisher supplied.",
    "Corporate announcements may contain promotional bias.",
    "Full-text redistribution rights are not established.",
]
