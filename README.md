# Production RAG & Evaluation Engine (ClickHouse Docs)

[![CI Pipeline](https://github.com/colliiiis/rag-eval-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/colliiiis/rag-eval-engine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-dc244c.svg)
![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)
![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy_strict-blue.svg)

An end-to-end **Retrieval-Augmented Generation (RAG)** microservice over **1,000 pages of ClickHouse technical documentation**, engineered with an **evaluation-driven** and **MLOps-first** architecture.

Unlike basic RAG prototypes, this repository focuses on measurable retrieval accuracy, hallucination reduction, out-of-domain query drift monitoring, and automated CI/CD quality gates.

---

## System Architecture

```mermaid
flowchart TD
    A["ClickHouse Docs<br/>(1,000 Markdown pages)"] --> B["Ingestion & Chunking<br/>(Fixed vs Markdown-Header)"]
    B --> C["Lexical Index<br/>(BM25Okapi)"]
    B --> D["Vector Store (Qdrant)<br/>(BAAI/bge-small-en-v1.5)"]
    C --> E["Reciprocal Rank Fusion<br/>(RRF Top-K)"]
    D --> E
    E --> F["Cross-Encoder Reranker<br/>(BAAI/bge-reranker-base)"]
    F --> G["FastAPI Service (/ask, /metrics)<br/>(Grounded Gen + Drift Telemetry)"]
```
## Key Engineering Highlights

- **Structure-Aware Ingestion (`src/ingestion/`):** Parses raw ClickHouse Markdown files, strips frontmatter and HTML comments, and preserves `H1 > H2 > H3` section breadcrumbs inside every chunk (**11,531** Markdown chunks vs **5,516** fixed-size chunks).
- **Two-Stage Hybrid Retrieval (`src/retrieval/`):** Fuses exact keyword matching (`BM25Okapi` with identifier-preserving regex tokenization for SQL/parameter names) and dense semantic search (`Qdrant` + `BAAI/bge-small-en-v1.5`) via Reciprocal Rank Fusion (RRF), followed by Cross-Encoder reranking (`BAAI/bge-reranker-base`).
- **Automated Evaluation Suite (`src/evaluation/`):**
  - **Retrieval Benchmark:** Evaluates `Recall@1`, `Recall@3`, `Recall@5`, and `MRR@5` across **78** domain-specific technical QA pairs.
  - **LLM-as-a-Judge Hallucination Audit:** Scores `Faithfulness`, `Answer Relevance`, and `Hallucination Rate` comparing naive dense retrieval against the hybrid reranked pipeline.
- **Production API & MLOps (`src/api/`, `src/monitoring/`):**
  - Asynchronous FastAPI endpoints (`/health`, `/ask`, `/metrics`) with strict Pydantic v2 schemas and inline `[doc_id]` source citations.
  - **Data Drift Detection:** Computes normalized corpus centroid embeddings at startup and tracks cosine distance for incoming user queries, flagging out-of-domain drift alerts alongside p50/p95 latency and token usage.
  - **CI/CD & Containerization:** Multi-stage Docker setup (`Dockerfile` + `docker-compose.yml`) and GitHub Actions pipeline enforcing `ruff`, `mypy --strict`, `pytest`, and Docker image builds on every push.

---

## Experimental Benchmarks

### 1. Chunking & Retrieval Evaluation (78 Technical Queries)

| Experiment | Recall@1 | Recall@3 | Recall@5 | MRR@5 | Latency (ms/q) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed-Size + BM25 | 0.705 | 0.872 | 0.923 | 0.791 | 79.1 |
| Markdown-Header + BM25 | 0.654 | 0.808 | 0.859 | 0.741 | 133.5 |
| Markdown-Header + Dense (bge-small) | 0.526 | 0.808 | 0.859 | 0.669 | 77.7 |
| Markdown-Header + Hybrid (RRF) | 0.679 | **0.885** | 0.910 | 0.779 | 171.0 |
| **Markdown-Header + Hybrid + Reranker** | **0.744** | 0.872 | **0.923** | **0.818** | 21,575.9 |

**Takeaways:**
- On technical documentation rich in SQL keywords and configuration flags, lexical BM25 (R@1 = 0.705) outperforms standalone dense embeddings (R@1 = 0.526).
- Combining BM25 + Dense via RRF and adding a Cross-Encoder reranker boosts **Recall@1 by +21.8 percentage points** (0.526 -> 0.744) and **MRR@5** from 0.669 to 0.818.

---

## Engineering Trade-offs & Architectural Decisions

- **Latency vs. Recall (Production Routing):** The cross-encoder reranker achieves the highest Recall@1 (0.744) but adds ~21s CPU latency. For interactive queries, hybrid mode provides 0.885 Recall@3 in 171ms.
- **Why Reciprocal Rank Fusion (RRF)?** BM25 and cosine similarity scores have different scales. RRF fuses results robustly without requiring score normalization.
- **Why Centroid Cosine Distance for Drift?** Allows O(1) out-of-domain detection at runtime without storing a full vector graph in memory.

### 2. End-to-End Generation & Hallucination Audit (Qwen2.5-3B)

| Pipeline | Avg Faithfulness | Avg Answer Relevance | Hallucination Rate |
| :--- | :---: | :---: | :---: |
| Baseline Dense RAG | 0.613 | 0.698 | 45.0% |
| **Hybrid + Reranker RAG** | **0.703** | **0.768** | **25.0%** |

**Takeaways:**
- Upgrading retrieval precision and enforcing strict context-grounding prompts **cut the hallucination rate nearly in half** (from `45.0%` down to `25.0%`) while improving answer relevance by **+7.0 percentage points**.

### 3. Adversarial Unanswerable Audit (12 Out-of-Scope Queries)

| System | Refusal Accuracy | Hallucinated Answers |
| :--- | :---: | :---: |
| Unconstrained LLM (`Qwen2.5-3B`) | 0.0% (0/12) | 100.0% (12/12) |
| **Grounded RAG Engine** | **100.0% (12/12)** | **0.0% (0/12)** |

## Live API Demo (Swagger UI)

<img src="https://github.com/colliiiis/rag-eval-engine/raw/main/docs/swagger_ui.png" alt="Swagger UI Demo" width="720" />

---

## Repository Structure

```text
rag-eval-engine/
├── .github/workflows/ci.yml        # Automated Ruff, Mypy, Pytest & Docker build CI
├── scripts/
│   ├── prepare_corpus.py           # ClickHouse docs cleaning & chunking CLI
│   ├── generate_eval_set.py        # Synthetic technical QA benchmark generator
│   ├── run_retrieval_benchmark.py  # Retrieval A/B evaluation runner
│   └── run_e2e_eval.py             # End-to-end LLM-as-a-Judge hallucination audit
├── src/
│   ├── api/                        # FastAPI app, routes & Pydantic request/response models
│   ├── evaluation/                 # Recall@k, MRR@k & LLM-as-a-Judge evaluator
│   ├── generation/                 # Context-grounded LLM generator with citations
│   ├── ingestion/                  # Markdown loader & Fixed/Header chunking strategies
│   ├── monitoring/                 # Latency, token usage & cosine query drift tracker
│   ├── retrieval/                  # BM25, Qdrant Dense & Hybrid RRF + Cross-Encoder
│   └── config.py                   # Environment-based settings (OpenAI-compatible)
├── tests/                          # Unit and API integration tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml                  # Ruff, Mypy (strict) & Pytest configuration
└── requirements.txt
```

---

## Quickstart

### 1. Local Setup

```bash
git clone https://github.com/colliiiis/rag-eval-engine.git
cd rag-eval-engine

python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env       # Configure LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL
```

### 2. Run Linters, Type Checks & Tests

```bash
ruff check src tests scripts
mypy src scripts
pytest
```

### 3. Start the API Server

```bash
PYTHONPATH=src uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Or run via Docker Compose:

```bash
docker compose up --build
```

---

## API Reference

### `POST /ask`

Query the ClickHouse knowledge base using `"bm25"`, `"dense"`, `"hybrid"`, or `"hybrid_rerank"`.

**Request:**
```json
{
  "question": "How does ReplacingMergeTree deduplicate rows during background merges?",
  "strategy": "hybrid_rerank",
  "top_k": 5
}
```

**Response:**
```json
{
  "question": "How does ReplacingMergeTree deduplicate rows during background merges?",
  "answer": "ReplacingMergeTree removes duplicate entries with the same sorting key value during background merges [engines/table-engines/mergetree-family/replacingmergetree.md].",
  "strategy_used": "hybrid_rerank",
  "citations": [
    {
      "doc_id": "engines/table-engines/mergetree-family/replacingmergetree.md",
      "section": "ReplacingMergeTree > Description",
      "source_url": "https://clickhouse.com/docs/engines/table-engines/mergetree-family/replacingmergetree",
      "score": 0.9412
    }
  ],
  "latency_ms": 842.3,
  "drift_distance": 0.2145,
  "is_drift_alert": false
}
```

### `GET /metrics`

Returns real-time telemetry and query drift statistics:

```json
{
  "total_requests": 42,
  "p50_latency_ms": 195.4,
  "p95_latency_ms": 890.1,
  "total_tokens": 38410,
  "avg_centroid_distance": 0.2418,
  "drift_alert_rate": 0.0238
}
```

---

## Ecosystem Integration (Automated SRE Remediation)

This RAG engine serves as the verified knowledge retrieval layer for [aiops-incident-triage](https://github.com/colliiiis/aiops-incident-triage) (powered by a QLoRA fine-tuned Qwen2.5-3B model on [Hugging Face](https://huggingface.co/colliiiins/qwen2.5-3b-aiops-triage-lora)):

1. **Incident Triage Service (:8000):** Sanitizes raw production logs (redacting secrets/PII), classifies root cause, and generates a targeted suggested_docs_query.
2. **ClickHouse RAG Engine (:8001):** Receives suggested_docs_query via POST /ask, runs Hybrid RRF retrieval, checks cosine query drift, and returns cited remediation steps.

```bash
# Start this RAG service on port 8001 for cross-service integration
PYTHONPATH=src uvicorn api.main:app --host 127.0.0.1 --port 8001
# Windows PowerShell: $env:PYTHONPATH="src"; uvicorn api.main:app --host 127.0.0.1 --port 8001
```

---
## Configuration

| Variable | Description | Default / Example |
| :--- | :--- | :--- |
| LLM_API_KEY | API key for any OpenAI-compatible provider (Ollama, Groq, OpenRouter) | ollama |
| LLM_BASE_URL | Base endpoint URL for LLM inference | http://localhost:11434/v1 |
| LLM_MODEL | Model identifier used for generation and LLM-as-a-Judge | qwen2.5:3b |

---

## Limitations & Future Roadmap

- **In-Memory Vector Storage:** Currently initializes Qdrant in memory at startup; migrating to a persistent Qdrant container volume will eliminate cold-start indexing.
- **CPU Reranker Latency:** Cross-Encoder inference takes ~21s on CPU; exporting BAAI/bge-reranker-base to ONNX Runtime or running on GPU will reduce latency below 150ms.
- **Synthetic Evaluation Set:** Automated QA pairs were generated via LLM; adding human-annotated golden queries and multi-judge cross-validation will further reduce evaluation bias.

---

## Security & Threat Model

This service is hardened against adversarial LLM and infrastructure attack vectors (see [SECURITY.md](SECURITY.md)):

| Attack Vector | Mitigation Control | Module |
| :--- | :--- | :--- |
| Indirect Prompt Injection | Context & user query wrapped in strict XML tags (<retrieved_context>, <untrusted_user_question>) with system override rules | src/generation/generator.py |
| Unicode Homoglyph & Zero-Width Smuggling | NFKC normalization and control-character stripping on all incoming queries | src/api/schemas.py |
| Hallucination / Out-of-Domain Abuse | Grounded generation with inline [doc_id] citations + O(1) cosine drift alerting | src/monitoring/tracker.py |
| Payload & Token Exhaustion (DoS) | Strict Pydantic length bounds (max_length=1000, top_k <= 10) | src/api/schemas.py |

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
