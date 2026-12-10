from news.settings import NEWS_BRONZE_DIR

DOCUMENT_VERSION = "1.0.0"

RAW_HTML_DIR = NEWS_BRONZE_DIR / "raw_html"

DOCUMENT_OUTPUT_PATH = (
    NEWS_BRONZE_DIR / "sec_documents.jsonl"
)

DOCUMENT_REPORT_PATH = (
    NEWS_BRONZE_DIR / "document_ingestion_report.json"
)

DOCUMENT_AUDIT_PATH = (
    NEWS_BRONZE_DIR / "document_audit.json"
)

SEC_HOST = "www.sec.gov"

REQUEST_TIMEOUT = (10, 45)

REQUEST_INTERVAL = 0.5

MAX_RESPONSE_BYTES = 15 * 1024 * 1024

MAX_DOCUMENT_TEXT_LENGTH = 2_000_000

MIN_DOCUMENT_TEXT_LENGTH = 100

MAX_EXHIBITS_PER_FILING = 5

ALLOWED_EXTENSIONS = (
    ".htm",
    ".html",
)

SUPPORTED_PRIMARY_FORMS = (
    "8-K",
    "8-K/A",
)
