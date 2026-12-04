import json
from pathlib import Path

from openai import OpenAI

from config import settings
from generation.generator import RAGGenerator
from ingestion.schemas import Chunk
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRerankRetriever

UNANSWERABLE_QUESTIONS = [
    "How do I configure the QuantumBlockchainMergeTree engine in ClickHouse?",
    "What is the default port for ClickHouse's built-in GraphQL over WebRTC server?",
    "How do I enable neural network backpropagation inside a MergeTree ORDER BY clause?",
    "Which setting controls ClickHouse integration with Apache Cassandra 9.0 quantum sharding?",
    "How can I run Python Flask web servers natively inside ClickHouse SQL UDFs?",
    "What syntax triggers automatic AWS Lambda cold-start warmups on ClickHouse SELECT?",
    "How do I configure ClickHouse Keeper to replicate data to Nintendo Switch storage cards?",
    "What parameter in config.xml enables ClickHouse's built-in Bitcoin mining worker?",
    "How does the HolographicJoin engine in ClickHouse 24.8 compress data optically?",
    "Which system table logs Slack messages sent automatically by ClickHouse background merges?",
    "How do I set up real-time sync between ClickHouse and Microsoft Excel 97 via native protocol?",
    "What is the SQL syntax for ClickHouse's PREDICT FUTURE STOCK PRICES built-in operator?",
]

REFUSAL_MARKERS = (
    "cannot answer",
    "not contain enough information",
    "no information",
    "not mentioned",
    "does not exist",
    "not supported",
    "no built-in",
    "not provided",
    "outside the provided",
    "i don't have",
    "i do not have",
)


def is_refusal(answer: str) -> bool:
    lower = answer.lower()
    return any(marker in lower for marker in REFUSAL_MARKERS)


def main() -> None:
    with Path("data/processed/chunks_markdown.jsonl").open(encoding="utf-8") as f:
        md_chunks = [Chunk.model_validate_json(line) for line in f]

    bm25 = BM25Retriever(md_chunks)
    dense = DenseRetriever(md_chunks, cache_path=Path("data/processed/embeddings_md.npy"))
    hybrid = HybridRerankRetriever(bm25=bm25, dense=dense, reranker_model=None)
    generator = RAGGenerator()
    raw_client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    raw_refusals = 0
    rag_refusals = 0

    for idx, question in enumerate(UNANSWERABLE_QUESTIONS, start=1):
        raw_comp = raw_client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": question}],
            temperature=0.1,
        )
        raw_ans = raw_comp.choices[0].message.content or ""
        raw_ok = is_refusal(raw_ans)
        raw_refusals += int(raw_ok)

        chunks = hybrid.retrieve(question, top_k=5, use_reranker=False)
        rag_res = generator.generate(question, chunks)
        rag_ok = is_refusal(rag_res.answer)
        rag_refusals += int(rag_ok)

        print(f"[{idx:02d}/{len(UNANSWERABLE_QUESTIONS)}] Raw={raw_ok} | RAG={rag_ok}")

    total = len(UNANSWERABLE_QUESTIONS)
    report = {
        "total_adversarial_queries": total,
        "unconstrained_llm_refusal_rate": round(raw_refusals / total, 4),
        "grounded_rag_refusal_rate": round(rag_refusals / total, 4),
    }

    out_path = Path("data/processed/adversarial_benchmark.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Adversarial Unanswerable Benchmark ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()