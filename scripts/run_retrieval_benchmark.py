import json
import time
from collections.abc import Callable
from pathlib import Path

from evaluation.metrics import evaluate_retrieval_batch
from evaluation.schemas import EvalSample
from ingestion.schemas import Chunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRerankRetriever
from retrieval.schemas import RetrievedChunk

SearchFn = Callable[[str], list[RetrievedChunk]]


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f]


def main() -> None:
    eval_path = Path("data/processed/eval_dataset.json")
    samples = [EvalSample.model_validate(item) for item in json.loads(eval_path.read_text("utf-8"))]
    print(f"Loaded {len(samples)} evaluation queries.\n")

    fixed_chunks = load_chunks(Path("data/processed/chunks_fixed.jsonl"))
    md_chunks = load_chunks(Path("data/processed/chunks_markdown.jsonl"))

    print("Building indexes...")
    bm25_fixed = BM25Retriever(fixed_chunks)
    bm25_md = BM25Retriever(md_chunks)
    dense_md = DenseRetriever(md_chunks, model_name="BAAI/bge-small-en-v1.5")
    hybrid_md = HybridRerankRetriever(
        bm25=bm25_md, dense=dense_md, reranker_model="BAAI/bge-reranker-base"
    )

    experiments: list[tuple[str, SearchFn]] = [
        ("1. Fixed + BM25", lambda q: bm25_fixed.retrieve(q, top_k=5)),
        ("2. Markdown + BM25", lambda q: bm25_md.retrieve(q, top_k=5)),
        ("3. Markdown + Dense (bge-small)", lambda q: dense_md.retrieve(q, top_k=5)),
        (
            "4. Markdown + Hybrid (RRF)",
            lambda q: hybrid_md.retrieve(q, top_k=5, use_reranker=False),
        ),
        (
            "5. Markdown + Hybrid + Reranker",
            lambda q: hybrid_md.retrieve(q, top_k=5, use_reranker=True),
        ),
    ]

    report: dict[str, dict[str, float]] = {}
    header = (
        f"{'Experiment':<34} | {'R@1':>6} | {'R@3':>6} | "
        f"{'R@5':>6} | {'MRR@5':>6} | {'ms/q':>6}"
    )
    print("\n" + header)
    print("-" * len(header))

    for name, search_fn in experiments:
        batch_pairs: list[tuple[list[str], list[str]]] = []
        t0 = time.perf_counter()
        for sample in samples:
            hits = search_fn(sample.question)
            retrieved_docs = [h.chunk.doc_id for h in hits]
            batch_pairs.append((retrieved_docs, sample.relevant_doc_ids))
        elapsed_ms = ((time.perf_counter() - t0) / len(samples)) * 1000

        metrics = evaluate_retrieval_batch(batch_pairs)
        report[name] = {
            **metrics.model_dump(),
            "avg_latency_ms": round(elapsed_ms, 1),
        }
        print(
            f"{name:<34} | {metrics.recall_at_1:>6.3f} | {metrics.recall_at_3:>6.3f} | "
            f"{metrics.recall_at_5:>6.3f} | {metrics.mrr_at_5:>6.3f} | {elapsed_ms:>6.1f}"
        )

    out_path = Path("data/processed/retrieval_benchmark.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull benchmark report saved to {out_path}")


if __name__ == "__main__":
    main()