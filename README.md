
End-to-end Retrieval-Augmented Generation service with automated retrieval & hallucination benchmarking, query drift telemetry, Docker containerization, and CI/CD.

- **Ingestion & Chunking (`src/ingestion/`):** Markdown parser with frontmatter/comment stripping, comparing `FixedSizeChunker` (5,516 chunks) vs. `MarkdownHeaderChunker` (11,531 chunks with hierarchical breadcrumbs) across 1,000 ClickHouse documentation pages.
- **Hybrid Retrieval & Reranking (`src/retrieval/`):** Combines lexical `BM25Okapi` (code-aware tokenization) and dense `Qdrant` (`BAAI/bge-small-en-v1.5`) via Reciprocal Rank Fusion (RRF), followed by `BAAI/bge-reranker-base` Cross-Encoder reranking.
- **Automated Evaluation (`src/evaluation/`):**
  - **Retrieval Benchmark:** 78 technical QA pairs evaluated on `Recall@1`, `Recall@3`, `Recall@5`, and `MRR@5`.
  - **LLM-as-a-Judge:** Automated auditing of `Faithfulness`, `Answer Relevance`, and `Hallucination Rate`.
- **Production API & MLOps (`src/api/`, `src/monitoring/`):** FastAPI service with `/ask`, `/health`, `/metrics`, cosine-distance query drift detection against knowledge base centroid, Docker setup, and GitHub Actions CI.

| Experiment | Recall@1 | Recall@3 | Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| Fixed-Size + BM25 | 0.705 | 0.872 | 0.923 | 0.791 |
| Markdown-Header + BM25 | 0.654 | 0.808 | 0.859 | 0.741 |
| Markdown-Header + Dense (`bge-small`) | 0.526 | 0.808 | 0.859 | 0.669 |
| Markdown-Header + Hybrid (RRF) | 0.679 | **0.885** | 0.910 | 0.779 |
| **Markdown-Header + Hybrid + Reranker** | **0.744** | 0.872 | **0.923** | **0.818** |

| Pipeline | Avg Faithfulness | Avg Answer Relevance | Hallucination Rate |
| :--- | :---: | :---: | :---: |
| Baseline Dense RAG | 0.613 | 0.698 | 45.0% |
| **Hybrid + Reranker RAG** | **0.703** | **0.768** | **25.0%** |

```bash

ruff check src tests scripts
mypy src scripts
pytest

PYTHONPATH=src uvicorn api.main:app --reload
```