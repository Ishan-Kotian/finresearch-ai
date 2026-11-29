<div align="center">

# FinResearch AI
### Multi-Agent Financial Research Analyst

**Evidence-first financial intelligence powered by SEC filings, hybrid retrieval and local language models.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white) ![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF) ![Ollama](https://img.shields.io/badge/Ollama-Qwen3_8B-black) ![Tests](https://img.shields.io/badge/Verified_tests-111-brightgreen) ![Status](https://img.shields.io/badge/Status-Active_development-orange)

[Overview](#overview) • [Architecture](#architecture) • [Benchmarks](#benchmarks) • [Quick start](#quick-start) • [Evaluation](#evaluation) • [Roadmap](#roadmap)

</div>

## Overview

FinResearch AI is an open-weight-model-first financial research platform under development. It combines structured financial data with SEC document intelligence to build a foundation for citation-grounded research and, eventually, specialized AI agents.

The goal is to reduce the effort required to discover, compare and verify financial evidence—not to automate trading or provide investment recommendations.

### Project snapshot

| Metric | Verified milestone |
|---|---:|
| Companies | 5: NVDA, AAPL, MSFT, GOOGL, AMD |
| SEC filings | 40 (10 annual, 30 quarterly) |
| Financial fact records | 4,139 |
| Market price records | 8,680 |
| Indexed evidence chunks | 7,325 |
| Embedding dimensions | 384 |
| Evaluation questions | 50 |
| Pooled evidence judgments required | 1,000 |
| Automated tests | 111 previously passed |
| Local LLM generation | 25.439 tokens/sec |

## Architecture

```mermaid
flowchart TD
    A[SEC EDGAR filings and XBRL facts] --> C[Python ingestion and Parquet staging]
    B[Historical market prices] --> C
    C -.-> D[Databricks Bronze / Silver / Gold - integration pending verification]
    C --> E[HTML parsing and section extraction]
    E --> F[Token-aware chunking and adaptive splitting]
    F --> G[BGE embeddings on Apple MPS]
    G --> H[FAISS dense retrieval]
    F --> I[BM25 sparse retrieval]
    H --> J[Reciprocal Rank Fusion]
    I --> J
    J --> K[BGE cross-encoder reranking]
    K --> L[Ranked evidence with SEC source URLs]
    L --> M[Candidate pooling and evaluation metrics]
    N[Ollama / Qwen3 8B] -.-> O[LLM-as-a-Judge - planned integration]
    M -.-> O
    L -.-> P[Citation-grounded RAG - planned]
    N -.-> P
    P -.-> Q[LangGraph specialist agents - planned]
    Q -.-> R[FastAPI and web application - planned]
```

Solid arrows indicate implemented local pipeline stages; dashed arrows indicate planned or not fully verified integrations.

<details>
<summary><b>Explore the retrieval pipeline</b></summary>

1. Parse SEC HTML into financial sections, preserving filing metadata and source URLs.
2. Chunk text using token windows with overlap; adapt oversized chunks to the embedding model's token limit.
3. Generate normalized 384-dimensional BGE embeddings.
4. Retrieve semantically similar passages with FAISS IndexFlatIP and lexical matches with BM25.
5. Combine ranked lists using reciprocal rank fusion (RRF).
6. Rerank the candidate pool using a BGE cross-encoder.
7. Return evidence with ticker, filing type, filing date, section, scores and original SEC source URL.

Metadata filtering supports ticker, form, section and filing date range. Index artifacts are validated against a manifest with checksums.

</details>

## Technology stack

| Layer | Technology | Status |
|---|---|---|
| Ingestion | Python, requests, pandas, yfinance, SEC EDGAR | Implemented |
| Storage | Parquet, NumPy, FAISS | Implemented |
| Lakehouse | Databricks Free Edition, Delta, PySpark | Integration verification pending |
| Document processing | BeautifulSoup, lxml, tiktoken | Implemented |
| Embeddings | BAAI/bge-small-en-v1.5, Sentence Transformers, PyTorch MPS | Implemented |
| Retrieval | FAISS, BM25, RRF | Implemented |
| Reranking | BAAI/bge-reranker-base | Implemented |
| Evaluation | Pydantic, pytest, pandas | Implemented; relevance labels pending |
| Annotation | Streamlit | Implementation supplied; runtime unverified |
| Local inference | Ollama 0.40.19, Qwen3 8B Q4_K_M | Benchmarked |
| LLM client | REST, Pydantic, retry handling | Implementation supplied; tests pending verification |
| Agents and serving | LangGraph, MCP, FastAPI, Next.js | Planned |
| Observability and deployment | MLflow, Langfuse, Docker, CI/CD | Planned |

## Benchmarks

Measurements were obtained locally on an Apple Silicon MacBook Pro (M3 Pro, 18 GB unified memory). These are development benchmarks, not production SLAs.

### Retrieval latency

| Method | Mean | P50 | P95 | P99 | Sequential requests/sec |
|---|---:|---:|---:|---:|---:|
| Dense FAISS | 62.173 ms | 64.996 ms | 76.703 ms | 82.404 ms | 16.057 |
| Hybrid BM25 + RRF | 109.037 ms | 121.083 ms | 142.620 ms | 143.312 ms | 9.168 |
| Hybrid + cross-encoder | 605.916 ms | 602.562 ms | 695.566 ms | 696.437 ms | 1.650 |

```mermaid
xychart-beta
    title "Mean retrieval latency (ms) — lower is better"
    x-axis [Dense, Hybrid, Reranked]
    y-axis "Milliseconds" 0 --> 700
    bar [62.173, 109.037, 605.916]
```

Dense and hybrid benchmarks used 50 sequential requests each; reranking used 15. Each used five distinct questions repeated across requests. No filter violations or empty results were observed. The reranker changed the top result in 9 of 15 requests; this is not proof of improved relevance.

<details>
<summary><b>Embedding and index build performance</b></summary>

| Metric | Result |
|---|---:|
| Corpus size | 7,325 chunks |
| Embedding matrix | 7,325 × 384 |
| Embedding generation including audit | 47.76 s |
| Embedding throughput | 153.36 chunks/s |
| FAISS index build | 0.0058 s |
| Complete indexing pipeline | 49.1 s |
| Combined index artifacts | 26.22 MiB |

</details>

### Local LLM inference

| Metric | Result |
|---|---:|
| Model | Qwen3 8B (8.2B parameters, Q4_K_M) |
| GPU allocation (observed) | 100% GPU |
| Active context | 4,096 tokens |
| Cold request latency | 5.536 s |
| Cold model load | 0.813 s |
| Warm mean latency | 3.322 s |
| Warm P50 / P95 / P99 | 3.125 / 4.475 / 4.497 s |
| Mean generation throughput | 25.439 tokens/s |
| Mean prompt throughput | 965.447 tokens/s |
| Warm requests | 15 |
| Truncated / unwanted thinking responses | 0 / 0 |

```mermaid
xychart-beta
    title "Warm LLM request latency (seconds)"
    x-axis [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
    y-axis "Seconds" 0 --> 5
    line [4.463,3.354,4.129,2.364,2.954,4.440,3.078,3.587,2.301,2.863,4.503,3.125,3.585,2.248,2.839]
```

<details>
<summary><b>Benchmark methodology and limitations</b></summary>

One model-unloaded request and 15 sequential warm requests (five questions, three repetitions) were measured using the local Ollama REST API. Thinking was disabled, temperature was zero, and the output budget was 256 tokens. Prompt caching may affect prompt throughput. Small-sample percentiles are descriptive only. No concurrency, sustained load or answer accuracy claims are made. The cold response omitted SEC filer-specific deadline distinctions, illustrating the need for grounded generation.

</details>

## Evaluation

The evaluation framework compares dense, sparse, hybrid and reranked retrieval using identical questions and metadata filters.

```mermaid
flowchart LR
    A[50 questions] --> B[Four retrieval methods]
    B --> C[2000 ranked results]
    C --> D[1000 unique query-passage pairs]
    D --> E[Blind relevance annotation]
    E --> F[Precision / Recall / MRR / MAP / NDCG]
    D -.-> G[Local AI judge - planned]
    G -.-> H[Human-AI agreement - planned]
```

| Dataset split | Questions | Candidate passages |
|---|---:|---:|
| Development | 30 | 604 |
| Held-out test | 20 | 396 |
| Total | 50 | 1,000 |

<details>
<summary><b>Relevance rubric and metrics</b></summary>

| Grade | Meaning |
|---|---|
| 0 | Irrelevant |
| 1 | Marginally relevant |
| 2 | Relevant |
| 3 | Highly relevant; directly answers the question |

Binary relevance uses grades 2 and 3. The engine computes Precision@K, pooled Recall@K, Hit Rate@K, MRR@K, MAP@K, NDCG@K and judgment coverage at K = 1, 3, 5, 10. Recall is relative to known pooled evidence, not exhaustive corpus relevance. Human labels and future AI labels remain separate. The test split is reserved for evaluation after tuning.

</details>

**Current result:** the metric engine is implemented and tested, but no fully labeled questions were available at the last verified run. Semantic retrieval quality scores are therefore not yet reported.

## Quick start

Prerequisites: Python 3.11, Git, internet access for public data and model downloads, and sufficient disk space. Apple Silicon MPS is the tested local acceleration environment.

From a local checkout of this repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a local `.env` file (never commit it):

```dotenv
SEC_USER_AGENT=Your Name your-email@example.com
START_DATE=2020-01-01
FILINGS_PER_COMPANY=8
DATABRICKS_CATALOG=finresearch
```

<details open>
<summary><b>Build the financial retrieval pipeline</b></summary>

```bash
python -m pipelines.ingest
python -m pipelines.prepare
python -m rag.build_corpus
python -m rag.adaptive_chunker
python -m rag.build_index
```

Public source data and generated indexes are intentionally excluded from Git. Rebuilding against live sources may produce different results from the historical benchmark snapshot.

</details>

<details>
<summary><b>Run retrieval benchmarks</b></summary>

```bash
python -m benchmarks.retrieval_benchmark
python -m benchmarks.hybrid_benchmark
python -m benchmarks.reranking_benchmark
```

</details>

<details>
<summary><b>Set up local LLM inference on macOS</b></summary>

```bash
brew install ollama
brew services start ollama
curl http://127.0.0.1:11434/api/version
ollama pull qwen3:8b
ollama run qwen3:8b --think=false
```

Exit the interactive model with `/bye`, then run:

```bash
ollama ps
python -m benchmarks.llm_benchmark
```

The benchmark writes `data/evaluation/llm_benchmark.json`. Local inference does not require a paid inference API. Stop the service when not needed with `brew services stop ollama`.

</details>

<details>
<summary><b>Build and evaluate the evidence dataset</b></summary>

```bash
python -m evaluation.build_dataset
python -m evaluation.candidate_pool
python -m streamlit run evaluation/label_evidence.py --server.address 127.0.0.1
```

The candidate pool builder refuses to overwrite an existing annotation CSV. Preserve existing judgments before rebuilding. The Streamlit interface has not yet been runtime-verified.

After completing development annotations:

```bash
python -m evaluation.evaluate_retrieval --split development --require-full
```

Do not tune against the held-out test split.

</details>

<details>
<summary><b>Run automated tests</b></summary>

```bash
python -m pytest tests/ -q
```

Last verified baseline: 111 passing tests. Additional Ollama client tests are pending verification. The badge is a manually maintained historical count, not a live CI result.

</details>

## Repository structure

```text
finresearch-ai/
├── config/          # Configuration and paths
├── pipelines/       # SEC and market data ingestion, preparation
├── rag/             # Parsing, chunking, embeddings, retrieval, reranking
├── evaluation/      # Dataset, candidate pooling, annotation, metrics
├── benchmarks/      # Retrieval and local LLM benchmarks
├── llm/             # Local LLM client (integration in progress)
├── prompts/         # Versioned prompts (in progress)
├── tests/           # Automated tests
├── data/            # Local generated artifacts (gitignored)
├── requirements.txt
└── README.md
```

## Roadmap

- [x] Phase 1 — Local SEC and market data ingestion and preparation
- [ ] Verify Databricks medallion tables end to end
- [x] Phase 2.1 — Financial document parsing and token-aware chunking
- [x] Phase 2.2 — Embedding generation and FAISS index
- [x] Phase 2.3 — Dense, sparse, hybrid retrieval and cross-encoder reranking
- [x] Phase 2.4 — Evaluation dataset, candidate pooling and metric engine
- [ ] Verify annotation UI and complete relevance labeling
- [x] Phase 2.4.6 — Local Ollama installation and inference benchmark
- [ ] Verify reusable Python LLM client and structured output tests
- [ ] LLM-as-a-Judge pilot, resumable annotation and human–AI agreement
- [ ] Retrieval quality comparison and hyperparameter tuning
- [ ] Phase 3 — Citation-grounded financial RAG
- [ ] Phase 4 — LangGraph multi-agent orchestration
- [ ] Phase 5 — MCP tools, memory and approval workflows
- [ ] Phase 6 — Financial knowledge graph
- [ ] Phase 7 — FastAPI and interactive web application
- [ ] Phase 8 — MLflow, Langfuse and evaluation observability
- [ ] Phase 9 — Docker, CI/CD and cloud deployment
- [ ] Phase 10 — Load testing, caching and scaling

<details>
<summary><b>Planned multi-agent architecture</b></summary>

```mermaid
flowchart TD
    U[Research question] --> S[Supervisor agent]
    S --> A[SEC evidence agent]
    S --> B[Financial fundamentals agent]
    S --> C[Market data agent]
    S --> D[News and competitor agent]
    S --> E[Risk agent]
    A --> V[Evidence critic]
    B --> V
    C --> V
    D --> V
    E --> V
    V --> R[Report generation agent]
    R --> H[Human review / cited report]
```

This is the intended design, not a deployed multi-agent system.

</details>

## Data sources and responsible use

- [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) — company submissions, XBRL facts and filing documents. Follow SEC fair-access requirements.
- [Yahoo Finance](https://finance.yahoo.com/) via yfinance — historical market data for local research. Verify licensing and redistribution rights before public deployment.
- [BGE embedding model](https://huggingface.co/BAAI/bge-small-en-v1.5) and [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base).
- [Qwen3 8B on Ollama](https://ollama.com/library/qwen3:8b) — local language model inference.

This project is for research and educational purposes. Generated content may contain errors and is not investment advice. Verify material claims against primary filings. No trading execution is implemented. Repository licensing is not specified here; third-party components retain their respective licenses.

---

<div align="center">

**FinResearch AI — from financial data to verifiable intelligence.**

[Back to top](#finresearch-ai)

</div>
