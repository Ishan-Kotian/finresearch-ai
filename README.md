<div align="center">

# FinResearch AI
### Multi-Agent Financial Research Analyst

**Evidence-first financial intelligence powered by SEC filings, hybrid retrieval and local language models.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white) ![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF) ![Ollama](https://img.shields.io/badge/Ollama-Qwen3_8B-black) [![Tests](https://github.com/Ishan-Kotian/finresearch-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/Ishan-Kotian/finresearch-ai/actions/workflows/tests.yml) ![Status](https://img.shields.io/badge/Status-Active_development-orange)

**[Try the live demo](https://finresearch-demo.vercel.app)** (also on [Hugging Face](https://huggingface.co/spaces/IshanKotian/finresearch-ai))

[Overview](#overview) • [Architecture](#architecture) • [Benchmarks](#benchmarks) • [Quick start](#quick-start) • [Evaluation](#evaluation) • [Roadmap](#roadmap)

</div>

## Overview

Ask a question about Apple, AMD, Alphabet, Microsoft or NVIDIA and get a report in which every figure cites an SEC filing or names the local dataset it came from.

A LangGraph supervisor splits the question into tasks for six specialists: financials, share prices, risk, peer comparison, SEC filings and company news. A rule-based critic then drops any finding that has no source, covers the wrong company, postdates the cutoff or conflicts with another specialist. Calculations are done in Python. The local language model reads filings and can write an optional summary. Sentences whose numbers or citations do not match the findings are left out.

The goal is to make financial evidence easier to find, compare and check. It does not automate trading or give investment recommendations.

### Project snapshot

| Metric | Verified milestone |
|---|---:|
| Companies | 5: NVDA, AAPL, MSFT, GOOGL, AMD |
| SEC filings | 40 (10 annual, 30 quarterly) |
| Financial fact records | 4,251 |
| Market price records | 8,680 |
| Indexed evidence chunks | 7,325 |
| Embedding dimensions | 384 |
| Evaluation questions | 50 |
| Pooled evidence judgments required | 1,000 |
| Figures correct in finished reports | 25 of 26 on the first scored run, 26 of 26 after one fix ([details](#finished-reports)) |
| Automated tests | 2,584 collected on a fresh checkout without the datasets: 2,352 passed, 232 skipped (two files that download a tokenizer were not run) |
| Local LLM generation | 25.439 tokens/sec |

## Architecture

```mermaid
flowchart TD
    Q[Question, companies, cutoff date] --> P[Planner]
    P -->|unclear or advice| C[Ask for clarification]
    P --> F[Financial analyst]
    P --> M[Market analyst]
    P --> K[Risk analyst]
    P --> O[Competitor analyst]
    P --> N[News analyst]
    P --> S[SEC researcher]
    F & M & K & O & N & S --> V[Critic]
    V --> R[Cited report with charts: HTML, Markdown and JSON]
    V -.-> L[Optional summary by local model]
    L -.->|numbers and citations checked| R
```

| Step | What it does | Code |
|---|---|---|
| Planner | Picks specialists and writes questions their resolvers accept. States any period it assumed. Rules only. | `agents/supervisor_planner.py` |
| Specialists | Five existing agents plus news. One failing does not stop the others. | `agents/nodes/`, `agents/supervisor_adapters.py` |
| Critic | Checks sources, companies, dates and conflicting figures. | `agents/supervisor_critic.py` |
| Report | Renders tables, charts, gaps, rejected findings and sources. | `agents/supervisor_report.py`, `agents/supervisor_charts.py` |
| Graph | Runs the steps, with a time budget and a trace. | `agents/graphs/supervisor.py` |

The SEC researcher uses this retrieval pipeline:

```mermaid
flowchart LR
    A[SEC filings] --> B[Sections and chunks]
    B --> D[BGE embeddings and FAISS]
    B --> E[BM25]
    D & E --> G[Rank fusion]
    G --> H[Cross-encoder reranking]
    H --> I[Qwen3 8B claims with citations]
    I --> J[Numeric and NLI verification]
```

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
| Evaluation | Pydantic, pytest, pandas | Implemented; report figures scored, retrieval relevance labels pending |
| Web pages | Streamlit | Research page implemented and tested; annotation page not verified |
| Local inference | Ollama 0.40.19, Qwen3 8B Q4_K_M | Benchmarked |
| LLM client | REST, Pydantic, retry handling | Implemented; tested with a mocked server |
| Agents | LangGraph | Six specialists and a supervisor implemented |
| Continuous integration | GitHub Actions | Tests on every push |
| Serving | FastAPI | Implemented for local use |
| Tool access | MCP | Seven read-only tools |
| Observability and deployment | MLflow, Langfuse, cloud hosting | Planned |
| Containers | Docker, Compose | API and web page |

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

### Finished reports

`evaluation/report_eval/` scores whole reports. It holds 23 questions about figures (26 values across five companies) and 8 questions the system should refuse or limit. The correct values in `answers.csv` were read from each company's 10-K by an AI assistant (Claude), without looking at the system's output. Each row links to its filing so the value can be checked. The scorer never shows the system's answer for a row that is still blank.

```bash
python -m evaluation.report_eval            # run the questions and score
python -m evaluation.report_eval claims     # collect filing claims to judge yes or no
```

Results on December 30, 2026:

| Run | Figures correct | Wrong | Missing | Questions refused or limited correctly |
|---|---|---|---|---|
| First scored run | 25 of 26 | 0 | 1 | 8 of 8 |
| After one fix | 26 of 26 | 0 | 0 | 8 of 8 |

The missing figure was Alphabet's gross margin. Alphabet files revenue and cost of revenue but no gross profit line, so gross profit is now calculated from those two. The fix was made after seeing the first result, so the second run is not an independent test.

This covers financial figures only. Claims taken from filing text have not been scored. The project author checked five of the 26 answers (Q01, Q07, Q12, Q16 and Q19) against the filings, and all five matched.

## Quick start

Prerequisites: Python 3.11, Git, internet access for public data and model downloads, and sufficient disk space. Apple Silicon MPS is the tested local acceleration environment.

From a local checkout of this repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-agents.txt
```

Create a local `.env` file (never commit it):

```dotenv
SEC_USER_AGENT=Your Name your-email@example.com
START_DATE=2020-01-01
FILINGS_PER_COMPANY=8
DATABRICKS_CATALOG=finresearch
```

### Ask a question

Build the local data first (next section). Then:

```bash
python -m agents.research "How did AMD and NVDA differ in gross margin and risk?"
python -m streamlit run apps/research_page.py --server.address 127.0.0.1
```

| Option | Effect |
|---|---|
| `--as-of 2025-12-31` | Use nothing published after this date |
| `--mode deep` | Also read SEC filings with the local model |
| `--summarize` | Add a short summary written by the local model |

Reports are saved to `data/agents/reports/` as one HTML file with charts, plus Markdown and JSON. To get a PDF, open the HTML file in a browser and print it. The default mode needs no language model unless the question asks about filings.

### Use the API

```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

| Request | Effect |
|---|---|
| `POST /research` | Queue a question and return a job |
| `GET /research/{id}` | Status and progress, plus the result once done |
| `GET /research/{id}/report.html` or `report.md` | The finished report |
| `DELETE /research/{id}` | Cancel; a running job stops after its current step |
| `GET /health`, `GET /ready` | Server is up; local data exists |

Questions run one at a time because the specialists share local models. Jobs are kept in memory and are lost when the server stops. Set `FINRESEARCH_API_KEY` to require an `X-API-Key` header.

### Use it from Claude (MCP)

The MCP server gives an AI assistant seven read-only tools: full research questions, company financials, share price performance, risk indicators, filing search, company news and data coverage. Results go through the same critic as reports, and each fact comes with its sources.

```bash
python -m mcp_server --print-config
```

In the Claude desktop app, open Settings > Developer > Edit Config, add the printed `finresearch` entry, and restart the app. The server runs on your computer. The tool results are sent to the assistant you use.

### Run it in Docker

```bash
docker compose up --build
```

This starts the API at `http://127.0.0.1:8000/docs` and the web page at `http://127.0.0.1:8501`. Build the local data first: the containers read your `data/` folder and can't change it. Ollama stays on your computer and is only needed for filings and summaries. The first question about filings downloads the search and checking models.

The containers run as a normal user with a read-only file system, and both ports are reachable only from your computer.

### Public demo

Live at [finresearch-demo.vercel.app](https://finresearch-demo.vercel.app). `demo/` is a small public version. It runs the financial specialist on SEC data and needs no language model. It leaves out share prices, because Yahoo's data may not be republished, along with risk, peers, news and filing text. Questions such as "Should I buy NVIDIA stock?" get five fixed financial checks and a disclaimer, never a buy or sell call.

```bash
python -m demo.build                                    # writes build/finresearch-demo
cd build/finresearch-demo && npx vercel --prod
```

For a free static Hugging Face Space with the same page, run `python -m demo.build --api https://your-project.vercel.app` and upload the two files in `build/space`.

<details open>
<summary><b>Build the financial retrieval pipeline</b></summary>

```bash
python -m pipelines.ingest
python -m pipelines.prepare
python -m rag.build_corpus
python -m rag.adaptive_chunker
python -m rag.build_index
```

Prepare the data the financial, market and news specialists read:

```bash
python -m financial.registry_audit
python -m financial.build_periods
python -m market.build_market_data
python -m news.ingest --start-date 2024-01-01 --end-date 2026-12-30
python -m news.corporate.registry --tickers NVDA MSFT AAPL GOOGL AMD
python -m news.corporate.ingest --tickers NVDA MSFT AAPL GOOGL AMD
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

Tests that need the generated datasets are skipped when those files are missing. The supervisor tests run the real financial, market, risk and competitor agents on synthetic data. The SEC researcher and the summary model are replaced with fakes.

</details>

## Repository structure

```text
finresearch-ai/
├── agents/          # Supervisor, specialists, guards and the command line tool
├── api/             # FastAPI service
├── apps/            # Streamlit pages
├── financial/       # Statements, growth, reconciliation, financial tools
├── market/          # Prices, returns, technical indicators
├── mcp_server/      # Read-only MCP tools
├── risk/            # Risk indicators, scenarios, stress tests
├── competitor/      # Peer comparison
├── segments/        # Segment data from inline XBRL
├── news/            # SEC 8-K and company feed ingestion
├── research/        # Query understanding and cited answers
├── verification/    # Numeric and NLI claim checks
├── rag/             # Parsing, chunking, retrieval, reranking
├── evaluation/      # Retrieval and judge evaluation
├── benchmarks/      # Latency and quality benchmarks
├── demo/            # Public demo for Vercel and Hugging Face
├── databricks/      # Medallion notebooks
├── pipelines/       # SEC and market data ingestion
├── llm/, prompts/   # Local model client and prompts
├── tests/
└── data/            # Generated locally, not in Git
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
- [x] Reusable Python LLM client and structured output tests
- [ ] LLM-as-a-Judge pilot, resumable annotation and human–AI agreement
- [ ] Retrieval quality comparison and hyperparameter tuning
- [x] Phase 3 — Citation-grounded financial RAG
- [x] Phase 4 — LangGraph specialists, supervisor, critic and report
- [x] Answer sheet and published score for figures in finished reports
- [ ] Judge and score claims taken from filing text
- [ ] Independent news sources, event tagging and event studies
- [x] Phase 5a — MCP tools
- [ ] Phase 5b — Memory and approval workflows
- [ ] Phase 6 — Financial knowledge graph
- [x] Phase 7a — Streamlit research page
- [x] Phase 7b — FastAPI service
- [ ] Phase 8 — MLflow, Langfuse and evaluation observability
- [x] Phase 9a — Automated tests and Docker build on GitHub Actions
- [x] Phase 9b — Docker
- [x] Phase 9c — Hosted demo with SEC financial figures
- [ ] Phase 10 — Load testing, caching and scaling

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
