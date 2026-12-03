import json
import time
from collections.abc import Callable
from pathlib import Path

from evaluation.rag_judge import RAGJudge
from evaluation.schemas import EvalSample
from generation.generator import RAGGenerator
from ingestion.schemas import Chunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRerankRetriever
from retrieval.schemas import RetrievedChunk

SearchFn = Callable[[str], list[RetrievedChunk]]


def main(num_samples: int = 30) -> None:
    eval_path = Path("data/processed/eval_dataset.json")
    samples = [EvalSample.model_validate(item) for item in json.loads(eval_path.read_text("utf-8"))]
    subset = samples[:num_samples]

    with Path("data/processed/chunks_markdown.jsonl").open(encoding="utf-8") as f:
        md_chunks = [Chunk.model_validate_json(line) for line in f]

    print("Initializing retrievers (will cache embeddings to disk on first run)...")
    bm25 = BM25Retriever(md_chunks)
    dense = DenseRetriever(md_chunks, cache_path=Path("data/processed/embeddings_md.npy"))
    hybrid = HybridRerankRetriever(bm25=bm25, dense=dense, reranker_model="BAAI/bge-reranker-base")

    generator = RAGGenerator()
    judge = RAGJudge()

    pipelines: list[tuple[str, SearchFn]] = [
        ("Baseline Dense RAG", lambda q: dense.retrieve(q, top_k=5)),
        (
            "Hybrid + Reranker RAG",
            lambda q: hybrid.retrieve(q, top_k=5, candidate_pool=10, use_reranker=True),
        ),
    ]

    summary: dict[str, dict[str, float]] = {}

    for pipe_name, retrieve_fn in pipelines:
        print(f"\n=== Evaluating: {pipe_name} ({len(subset)} queries) ===")
        faith_scores: list[float] = []
        rel_scores: list[float] = []
        hallucinations = 0
        latencies: list[float] = []

        for idx, sample in enumerate(subset, start=1):
            try:
                t0 = time.perf_counter()
                chunks = retrieve_fn(sample.question)
                rag_resp = generator.generate(sample.question, chunks)
                total_ms = (time.perf_counter() - t0) * 1000

                verdict = judge.evaluate(
                    question=sample.question,
                    answer=rag_resp.answer,
                    ground_truth=sample.ground_truth_answer,
                    retrieved_chunks=chunks,
                )
                faith_scores.append(verdict.faithfulness)
                rel_scores.append(verdict.answer_relevance)
                latencies.append(total_ms)
                if verdict.faithfulness < 0.8:
                    hallucinations += 1

                print(
                    f"[{idx}/{len(subset)}] Faith={verdict.faithfulness:.2f} | "
                    f"Rel={verdict.answer_relevance:.2f} | {total_ms:.0f}ms"
                )
                time.sleep(0.3)
            except Exception as exc:
                print(f"[{idx}/{len(subset)}] Error on {sample.question_id}: {exc}")

        n = max(1, len(faith_scores))
        summary[pipe_name] = {
            "evaluated_queries": len(faith_scores),
            "avg_faithfulness": round(sum(faith_scores) / n, 4),
            "avg_answer_relevance": round(sum(rel_scores) / n, 4),
            "hallucination_rate": round(hallucinations / n, 4),
            "avg_e2e_latency_ms": round(sum(latencies) / n, 1),
        }

    out_path = Path("data/processed/e2e_benchmark.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== E2E Generation & Hallucination Benchmark ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()