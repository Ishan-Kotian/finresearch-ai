<div align="center">

# FinResearch AI

**Ask a question about a tech company. Get an answer where every figure links to its SEC filing.**

[![Live demo](https://img.shields.io/badge/Live_demo-open-00463c?style=for-the-badge)](https://finresearch-demo.vercel.app) [![Hugging Face](https://img.shields.io/badge/Hugging_Face-Space-ff6f59?style=for-the-badge)](https://huggingface.co/spaces/IshanKotian/finresearch-ai)

[![Tests](https://github.com/Ishan-Kotian/finresearch-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/Ishan-Kotian/finresearch-ai/actions/workflows/tests.yml) ![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-agents-1c3c3c) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

[Try it](#try-it) · [Install](#install) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Test results](#test-results) · [Code map](#code-map) · [Limits](#limits-and-next-steps)

[![The demo comparing AMD and NVIDIA gross margins](docs/demo.jpg)](https://finresearch-demo.vercel.app)

</div>

## Try it

Click a question to open it on the live site with the answer loaded.

| Question | What you will see |
|---|---|
| [How did AMD and NVIDIA differ in gross margin?](https://finresearch-demo.vercel.app/?q=How%20did%20AMD%20and%20NVIDIA%20differ%20in%20gross%20margin%3F) | Two companies whose fiscal years end a month apart, matched by date |
| [What was Alphabet's gross margin in FY2025?](https://finresearch-demo.vercel.app/?q=What%20was%20Alphabet%27s%20gross%20margin%20in%20FY2025%3F) | A figure Alphabet does not report, worked out from two that it does |
| [Compare Apple, AMD, Alphabet, Microsoft and NVIDIA revenue growth](https://finresearch-demo.vercel.app/?q=Compare%20Apple%2C%20AMD%2C%20Alphabet%2C%20Microsoft%20and%20NVIDIA%20revenue%20growth) | All five companies in one table and chart |
| [Should I buy NVIDIA stock?](https://finresearch-demo.vercel.app/?q=Should%20I%20buy%20NVIDIA%20stock%3F) | Five financial checks and a disclaimer, with no buy or sell call |

On the site, pick an earlier date in "Only filings public by" and ask again. The answer changes to what was known on that day.

## Install

You need [Python 3.11 or newer](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads). Copy these three lines:

```bash
git clone https://github.com/Ishan-Kotian/finresearch-ai.git
cd finresearch-ai
python3 quickstart.py
```

The script asks for your name and email, because the SEC wants to know who is downloading. It then installs the libraries, downloads the figures and opens the site at `http://127.0.0.1:8000`. No API key, no paid service and no language model.

| Command | What you get | Extra needs |
|---|---|---|
| `python3 quickstart.py` | The website above, running on your computer | About 400 MB |
| `python3 quickstart.py --full` | Adds share prices, risk, peer comparison and news | Several GB |
| `python3 quickstart.py --filings` | Adds answers from the text of the filings | Several GB and [Ollama](https://ollama.com/download) |
| `python3 quickstart.py --refresh` | Downloads the latest figures again | |

Press Ctrl+C to stop. Run the same command to start again, and it skips what is already done. On Windows, type `python` in place of `python3`. The script has been tested on Linux, not yet on Windows.

<details>
<summary><b>Something went wrong?</b></summary>

| Message | Fix |
|---|---|
| `python3: command not found` | Install Python from python.org, then open a new terminal |
| `Python 3.11 or newer is needed` | Run it with a newer version, such as `python3.12 quickstart.py` |
| `The SEC refused the download` | Open `.env` and put your real name and email in `SEC_USER_AGENT` |
| `address already in use` | Add `--port 8100` |
| Questions about filings fail | Start Ollama and run `ollama pull qwen3:8b` |

</details>

<details>
<summary><b>Ask from the command line</b></summary>

After `python3 quickstart.py --full`:

```bash
source .venv/bin/activate
python -m agents.research "How did AMD and NVDA differ in gross margin and risk?"
```

| Option | Effect |
|---|---|
| `--as-of 2025-12-31` | Use nothing published after this date |
| `--mode deep` | Also read SEC filings with the local model |
| `--summarize` | Add a short summary written by the local model |

Reports are saved to `data/agents/reports/` as one HTML file with charts, plus Markdown and JSON.

</details>

<details>
<summary><b>Set up the local language model (macOS)</b></summary>

```bash
brew install ollama
brew services start ollama
ollama pull qwen3:8b
```

Only questions about filing text and the optional summary use it. Stop it with `brew services stop ollama`.

</details>

<details>
<summary><b>Run it in Docker</b></summary>

```bash
docker compose up --build
```

This starts the API at `http://127.0.0.1:8000/docs` and the web page at `http://127.0.0.1:8501`. Build the local data first: the containers read your `data/` folder and can't change it. Ollama stays on your computer and is only needed for filings and summaries. The first question about filings downloads the search and checking models.

The containers run as a normal user with a read-only file system, and both ports are reachable only from your computer.

</details>

<details>
<summary><b>Use the API</b></summary>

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

</details>

<details>
<summary><b>Use it from Claude (MCP)</b></summary>

The MCP server gives an AI assistant seven read-only tools: full research questions, company financials, share price performance, risk indicators, filing search, company news and data coverage. Results go through the same critic as reports, and each fact comes with its sources.

```bash
python -m mcp_server --print-config
```

In the Claude desktop app, open Settings > Developer > Edit Config, add the printed `finresearch` entry, and restart the app. The server runs on your computer. The tool results are sent to the assistant you use.

</details>

<details>
<summary><b>Deploy your own copy of the website</b></summary>

Live at [finresearch-demo.vercel.app](https://finresearch-demo.vercel.app). `demo/` is a small public version. It runs the financial specialist on SEC data and needs no language model. It leaves out share prices, because Yahoo's data may not be republished, along with risk, peers, news and filing text. Questions such as "Should I buy NVIDIA stock?" get five fixed financial checks and a disclaimer, never a buy or sell call.

```bash
python -m demo.build                                    # writes build/finresearch-demo
cd build/finresearch-demo && npx vercel --prod
```

For a free static Hugging Face Space with the same page, run `python -m demo.build --api https://your-project.vercel.app` and upload the two files in `build/space`.

</details>

<details>
<summary><b>Set it up by hand</b></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-agents.txt
cp .env.example .env          # then put your name and email in it

python -m pipelines.ingest
python -m pipelines.prepare
python -m financial.registry_audit
python -m financial.build_periods
python -m market.build_market_data

python -m news.ingest --start-date 2024-01-01 --end-date 2026-12-30
python -m news.corporate.registry --tickers NVDA MSFT AAPL GOOGL AMD
python -m news.corporate.ingest --tickers NVDA MSFT AAPL GOOGL AMD

# Only for questions about filing text
python -m rag.build_corpus
python -m rag.adaptive_chunker
python -m rag.build_index

python -m streamlit run apps/research_page.py --server.address 127.0.0.1
```

The data folder is not in Git. Live sources change, so your numbers of records may differ from the ones quoted here.

</details>

<details>
<summary><b>Run the tests</b></summary>

```bash
python -m pytest tests/ -q
```

2,595 tests are collected on a fresh checkout without the datasets: 2,363 passed and 232 were skipped because they need the data. Two files that download a tokenizer were not run. The supervisor tests run the real financial, market, risk and competitor agents on synthetic data. The SEC researcher and the summary model are replaced with fakes.

</details>

## How it works

```mermaid
flowchart TD
    Q["Your question and cutoff date"] --> P["Planner<br/>writes one narrow task per specialist"]
    P -->|"unclear, or asks for a forecast"| C["Asks you to rephrase"]
    P --> F["Financials"] & M["Share prices"] & K["Risk"] & O["Peers"] & S["Filing text"] & N["News"]
    F & M & K & O & S & N --> V["Critic<br/>drops anything without a source"]
    V --> R["Report with charts and links"]
    V -.-> L["Optional summary by a local model"]
    L -.->|"numbers and citations checked"| R
```

The planner, the critic and the calculations are plain Python rules. A language model is used in two places: reading filing text, and writing the optional summary. The live demo runs the financial specialist only.

<details>
<summary><b>Follow one question from start to finish</b></summary>

**Question:** How did AMD and NVIDIA differ in gross margin?

1. The planner finds two companies and one measure. NVIDIA's fiscal year ends in January and AMD's in December, so it matches them by date: AMD FY2025 and NVIDIA FY2026. The report states this choice.
2. It writes four tasks: a financial statement and a growth figure for each company.
3. The financial specialist looks up each number in the filed data, using only filings that were public by the cutoff date. It calculates the margins with exact decimals.
4. The critic checks 40 findings for a source, the right company and a date before the cutoff. It drops none this time.
5. The report puts the asked measure first: 71.1% for NVIDIA, 49.5% for AMD. Each figure links to its filing.

</details>

<details>
<summary><b>How it reads filing text</b></summary>

```mermaid
flowchart LR
    A["SEC filings"] --> B["Sections and chunks"]
    B --> D["BGE embeddings<br/>and FAISS"]
    B --> E["BM25<br/>keyword search"]
    D & E --> G["Rank fusion"]
    G --> H["Cross-encoder<br/>reranking"]
    H --> I["Qwen3 8B writes<br/>claims with citations"]
    I --> J["Number check and<br/>entailment check"]
```

Meaning-based and keyword search each miss things the other finds, so the results are merged before reranking. Each claim is then compared with the passage it cites. Claims the passage does not support are left out.

</details>

<details>
<summary><b>Design choices and why</b></summary>

| Choice | Reason |
|---|---|
| Python does the math | Language models make arithmetic mistakes that look right |
| Every fact keeps its filing date | Testing an idea on past data must not use numbers nobody had yet (look-ahead bias) |
| Companies are matched by year-end date | Matching by label would put AMD FY2025 beside NVIDIA FY2025, which ended 11 months earlier |
| A missing figure is reported as missing | A guess would look the same as a real number |
| The model runs locally | Questions stay on your computer and cost nothing |
| One specialist can fail alone | The others still answer, and the report says what is missing |

</details>

## Tech stack

| Job | Tools | Why |
|---|---|---|
| Agents | LangGraph, Pydantic | Specialists run as separate steps, and each result has a fixed shape |
| Data | SEC EDGAR, pandas, Parquet | Official figures with filing dates, stored in small files |
| Search | FAISS, BM25, BGE embeddings and reranker | Finds passages by meaning and by exact words |
| Checking | DeBERTa entailment model, decimal arithmetic | Compares claims with their sources |
| Language model | Qwen3 8B on Ollama | Runs on a laptop, no API key |
| API and pages | FastAPI, Streamlit, plain HTML and JavaScript | One backend for the site, scripts and other apps |
| AI assistants | MCP server with seven read-only tools | Lets Claude and similar apps ask for figures |
| Hosting | Vercel, Hugging Face Spaces, Docker | The demo is free to host |
| Quality | pytest, GitHub Actions | Tests and a Docker build on every push |

## Test results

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

<details>
<summary><b>Search and language model speed</b></summary>

#### Retrieval latency

| Method | Mean | P50 | P95 | P99 | Sequential requests/sec |
|---|---:|---:|---:|---:|---:|
| Dense FAISS | 62.173 ms | 64.996 ms | 76.703 ms | 82.404 ms | 16.057 |
| Hybrid BM25 + RRF | 109.037 ms | 121.083 ms | 142.620 ms | 143.312 ms | 9.168 |
| Hybrid + cross-encoder | 605.916 ms | 602.562 ms | 695.566 ms | 696.437 ms | 1.650 |

```mermaid
xychart-beta
    title "Mean retrieval latency (ms), lower is better"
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

#### Local LLM inference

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

</details>

<details>
<summary><b>Search quality evaluation (labels still needed)</b></summary>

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

#### Relevance rubric and metrics

| Grade | Meaning |
|---|---|
| 0 | Irrelevant |
| 1 | Marginally relevant |
| 2 | Relevant |
| 3 | Highly relevant; directly answers the question |

Binary relevance uses grades 2 and 3. The engine computes Precision@K, pooled Recall@K, Hit Rate@K, MRR@K, MAP@K, NDCG@K and judgment coverage at K = 1, 3, 5, 10. Recall is relative to known pooled evidence, not exhaustive corpus relevance. Human labels and future AI labels remain separate. The test split is reserved for evaluation after tuning.

**Current result:** the metric engine is implemented and tested, but no fully labeled questions were available at the last verified run. Semantic retrieval quality scores are therefore not yet reported.

</details>

## Code map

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
├── quickstart.py    # One-command setup
└── data/            # Generated locally, not in Git
```

Good places to start reading: [`agents/graphs/supervisor.py`](agents/graphs/supervisor.py) for the workflow, [`agents/supervisor_critic.py`](agents/supervisor_critic.py) for the checks, and [`demo/server.py`](demo/server.py) for the live site.

## Limits and next steps

- Five companies: Apple, AMD, Alphabet, Microsoft and NVIDIA.
- Data does not update by itself. Run `quickstart.py --refresh` for new filings.
- The 26 scored figures are financial. Claims taken from filing text have not been scored.
- Share prices come from Yahoo Finance and are for local use only, so the public demo leaves them out.

<details>
<summary><b>Roadmap</b></summary>

- [x] Phase 1: Local SEC and market data ingestion and preparation
- [ ] Verify Databricks medallion tables end to end
- [x] Phase 2.1: Financial document parsing and token-aware chunking
- [x] Phase 2.2: Embedding generation and FAISS index
- [x] Phase 2.3: Dense, sparse, hybrid retrieval and cross-encoder reranking
- [x] Phase 2.4: Evaluation dataset, candidate pooling and metric engine
- [ ] Verify annotation UI and complete relevance labeling
- [x] Phase 2.4.6: Local Ollama installation and inference benchmark
- [x] Reusable Python LLM client and structured output tests
- [ ] LLM-as-a-Judge pilot, resumable annotation and human–AI agreement
- [ ] Retrieval quality comparison and hyperparameter tuning
- [x] Phase 3: Citation-grounded financial RAG
- [x] Phase 4: LangGraph specialists, supervisor, critic and report
- [x] Answer sheet and published score for figures in finished reports
- [ ] Judge and score claims taken from filing text
- [ ] Independent news sources, event tagging and event studies
- [x] Phase 5a: MCP tools
- [ ] Phase 5b: Memory and approval workflows
- [ ] Phase 6: Financial knowledge graph
- [x] Phase 7a: Streamlit research page
- [x] Phase 7b: FastAPI service
- [ ] Phase 8: MLflow, Langfuse and evaluation observability
- [x] Phase 9a: Automated tests and Docker build on GitHub Actions
- [x] Phase 9b: Docker
- [x] Phase 9c: Hosted demo with SEC financial figures
- [ ] Phase 10: Load testing, caching and scaling

</details>

## Data sources and disclaimer

Figures and filings come from [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). Share prices come from [Yahoo Finance](https://finance.yahoo.com/) through yfinance. Models: [BGE embeddings](https://huggingface.co/BAAI/bge-small-en-v1.5), [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base) and [Qwen3 8B](https://ollama.com/library/qwen3:8b).

This project is for research and education. It can contain errors and is not investment advice. Check important figures against the linked filings. The repository has no license yet, and third-party parts keep their own.

<div align="center">

Built by [Ishan Kotian](https://github.com/Ishan-Kotian) · [Back to top](#finresearch-ai)

</div>
