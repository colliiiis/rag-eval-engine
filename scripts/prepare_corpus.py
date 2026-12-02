import json
from pathlib import Path

from ingestion.chunkers import FixedSizeChunker, MarkdownHeaderChunker
from ingestion.loader import load_clickhouse_docs


def main() -> None:
    raw_dir = Path("data/raw/clickhouse_docs")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all non-trivial markdown docs (excluding release notes / whats-new)
    all_docs = load_clickhouse_docs(raw_dir, subdirs=None, min_chars=300)
    docs = [
        d for d in all_docs
        if not d.doc_id.startswith(("whats-new/", "development/", "about-us/"))
    ]
    print(f"Loaded {len(docs)} technical documents")

    docs_path = out_dir / "documents.jsonl"
    with docs_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc.model_dump_json() + "\n")

    fixed_chunker = FixedSizeChunker(chunk_size=512, chunk_overlap=64)
    fixed_chunks = fixed_chunker.chunk_corpus(docs)
    with (out_dir / "chunks_fixed.jsonl").open("w", encoding="utf-8") as f:
        for chunk in fixed_chunks:
            f.write(chunk.model_dump_json() + "\n")

    md_chunker = MarkdownHeaderChunker(chunk_size=512, chunk_overlap=64)
    md_chunks = md_chunker.chunk_corpus(docs)
    with (out_dir / "chunks_markdown.jsonl").open("w", encoding="utf-8") as f:
        for chunk in md_chunks:
            f.write(chunk.model_dump_json() + "\n")

    stats = {
        "total_documents": len(docs),
        "fixed_chunks_count": len(fixed_chunks),
        "markdown_chunks_count": len(md_chunks),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Corpus preparation finished:", stats)


if __name__ == "__main__":
    main()