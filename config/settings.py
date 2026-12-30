import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Data directories
DATA_DIR = BASE_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
STAGING_DIR = DATA_DIR / "staging"

SEC_DIR = BRONZE_DIR / "sec"
FILINGS_DIR = BRONZE_DIR / "filings"
MARKET_DIR = BRONZE_DIR / "market"

# SEC configuration
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")
SEC_DATA_URL = "https://data.sec.gov"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data"

# Historical data configuration
START_DATE = os.getenv("START_DATE", "2020-01-01")
FILINGS_PER_COMPANY = int(
    os.getenv("FILINGS_PER_COMPANY", "8")
)

# Databricks configuration
DATABRICKS_CATALOG = os.getenv(
    "DATABRICKS_CATALOG", "finresearch"
)

# Company ticker and SEC CIK mapping
COMPANIES = {
    "NVDA": "0001045810",
    "MSFT": "0000789019",
    "AAPL": "0000320193",
    "GOOGL": "0001652044",
    "AMD": "0000002488",
}

def make_directory(directory):
    """Hosts such as Vercel have a read-only disk and only read data."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass


# Create required directories
for directory in [
    SEC_DIR,
    FILINGS_DIR,
    MARKET_DIR,
    STAGING_DIR,
]:
    make_directory(directory)


# ----------------------------------------
# RAG Configuration
# ----------------------------------------

PROCESSED_DIR = DATA_DIR / "processed"
DOCUMENTS_DIR = PROCESSED_DIR / "documents"
CHUNKS_DIR = PROCESSED_DIR / "chunks"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

CHUNK_SIZE = 350
CHUNK_OVERLAP = 60
MIN_CHUNK_TOKENS = 30
TOKENIZER_NAME = "cl100k_base"

for directory in [
    PROCESSED_DIR,
    DOCUMENTS_DIR,
    CHUNKS_DIR,
    VECTORSTORE_DIR,
]:
    make_directory(directory)

# ==========================================
# EMBEDDING MODEL CONFIGURATION
# ==========================================

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DIMENSION = 384

EMBEDDING_BATCH_SIZE = 32

EMBEDDING_MAX_LENGTH = 512

EMBEDDING_DEVICE = "auto"

NORMALIZE_EMBEDDINGS = True

QUERY_INSTRUCTION = (
    "Represent this sentence for searching "
    "relevant passages: "
)

# ==========================================
# VECTOR STORE CONFIGURATION
# ==========================================

CORPUS_PATH = (
    CHUNKS_DIR / "financial_chunks.parquet"
)

EMBEDDINGS_PATH = (
    VECTORSTORE_DIR / "financial_embeddings.npy"
)

VECTOR_METADATA_PATH = (
    VECTORSTORE_DIR / "vector_metadata.parquet"
)

FAISS_INDEX_PATH = (
    VECTORSTORE_DIR / "financial_index.faiss"
)

INDEX_MANIFEST_PATH = (
    VECTORSTORE_DIR / "index_manifest.json"
)

TOP_K_RESULTS = 10

# ==========================================
# ADAPTIVE CHUNKING CONFIGURATION
# ==========================================

ADAPTIVE_CHUNK_SIZE = 450

ADAPTIVE_CHUNK_OVERLAP = 50

EMBEDDING_CORPUS_PATH = (
    CHUNKS_DIR / "embedding_chunks.parquet"
)

EMBEDDING_CORPUS_STATS_PATH = (
    CHUNKS_DIR / "embedding_corpus_statistics.json"
)
# ==========================================
# FINANCIAL RETRIEVAL CONFIGURATION
# ==========================================

RETRIEVAL_TOP_K = 5

RETRIEVAL_MAX_TOP_K = 50

RETRIEVAL_MIN_SIMILARITY = 0.0

RETRIEVAL_DEDUPLICATE = True

VERIFY_INDEX_CHECKSUMS = True

# ==========================================
# HYBRID RETRIEVAL CONFIGURATION
# ==========================================

BM25_K1 = 1.5

BM25_B = 0.75

DENSE_CANDIDATE_K = 30

SPARSE_CANDIDATE_K = 30

RRF_K = 60

DENSE_WEIGHT = 1.0

SPARSE_WEIGHT = 1.0

HYBRID_TOP_K = 10

# ==========================================
# CROSS-ENCODER RERANKING CONFIGURATION
# ==========================================

RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

RERANKER_MAX_LENGTH = 512

RERANKER_BATCH_SIZE = 8

RERANKER_CANDIDATE_K = 20

RERANKER_TOP_K = 5

# ==========================================
# RETRIEVAL EVALUATION CONFIGURATION
# ==========================================

EVALUATION_DIR = DATA_DIR / "evaluation"

EVALUATION_QUERIES_PATH = (
    EVALUATION_DIR / "queries.jsonl"
)

EVALUATION_POOL_PATH = (
    EVALUATION_DIR / "candidate_pool.parquet"
)

EVALUATION_LABELS_PATH = (
    EVALUATION_DIR / "relevance_labels.csv"
)

EVALUATION_RANKINGS_PATH = (
    EVALUATION_DIR / "retrieval_rankings.parquet"
)

EVALUATION_REPORT_PATH = (
    EVALUATION_DIR / "evaluation_report.json"
)

EVALUATION_MANIFEST_PATH = (
    EVALUATION_DIR / "evaluation_manifest.json"
)

EVALUATION_DATASET_VERSION = "1.0.0"

EVALUATION_K_VALUES = [1, 3, 5, 10]

EVALUATION_POOL_DEPTH = 10

EVALUATION_RERANK_CANDIDATES = 20

EVALUATION_RELEVANCE_THRESHOLD = 2

EVALUATION_RANDOM_SEED = 42

# ==========================================
# LOCAL LLM CONFIGURATION
# ==========================================

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
)

LLM_MODEL_NAME = "qwen3:8b"
LLM_CONTEXT_LENGTH = 4096
LLM_MAX_OUTPUT_TOKENS = 512

LLM_TEMPERATURE = 0.0
LLM_SEED = 42
LLM_THINK = False

LLM_TIMEOUT_SECONDS = 180
LLM_MAX_RETRIES = 2
LLM_KEEP_ALIVE = "5m"


# ==========================================
# LLM-AS-A-JUDGE CONFIGURATION
# ==========================================

JUDGE_MODEL_NAME = LLM_MODEL_NAME
JUDGE_PROMPT_VERSION = "1.0.0"
JUDGE_TEMPERATURE = 0.0

JUDGE_OUTPUT_PATH = (
    EVALUATION_DIR / "ai_relevance_labels.jsonl"
)

JUDGE_MANIFEST_PATH = (
    EVALUATION_DIR / "judge_manifest.json"
)

JUDGE_AGREEMENT_PATH = (
    EVALUATION_DIR / "judge_agreement.json"
)

JUDGE_PILOT_SIZE = 20
JUDGE_RANDOM_SEED = 42



# ============================================================
# PHASE 3 — FINANCIAL RESEARCH RAG
# ============================================================

RESEARCH_DEFAULT_MODE = "fast"

RESEARCH_SUPPORTED_MODES = [
    "fast",
    "deep",
]

RESEARCH_TOP_K = 5

RESEARCH_MAX_TOP_K = 10

RESEARCH_RERANK_CANDIDATES = 20

RESEARCH_MAX_QUESTION_CHARS = 2000

RESEARCH_CONTEXT_TOKEN_BUDGET = 2000

RESEARCH_MAX_OUTPUT_TOKENS = 768

RESEARCH_TEMPERATURE = 0.0

RESEARCH_PROMPT_VERSION = "1.0.0"

RESEARCH_REQUIRE_CITATIONS = True

RESEARCH_SUPPORTED_TICKERS = [
    "AAPL",
    "AMD",
    "GOOGL",
    "MSFT",
    "NVDA",
]



# ============================================================
# PHASE 3.4 — FINANCIAL CONTEXT MANAGEMENT
# ============================================================

RESEARCH_TOKENIZER_NAME = "Qwen/Qwen3-8B"

RESEARCH_CONTEXT_WINDOW = LLM_CONTEXT_LENGTH

RESEARCH_PROMPT_TOKEN_RESERVE = 768

RESEARCH_CONTEXT_SAFETY_MARGIN = 256

RESEARCH_CONTEXT_BUILDER_VERSION = "1.0.0"

RESEARCH_MIN_EVIDENCE_PER_COMPANY = 1

# Semantic financial claim verification

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"

NLI_DEVICE = "auto"

NLI_BATCH_SIZE = 8

NLI_MAX_LENGTH = 512

NLI_ENTAILMENT_THRESHOLD = 0.80

NLI_CONTRADICTION_THRESHOLD = 0.80

NLI_VERIFICATION_VERSION = "1.1.0"

NLI_REPORT_PATH = (
    EVALUATION_DIR
    / "reports"
    / "nli_benchmark.json"
)