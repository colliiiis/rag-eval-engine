import pytest

from ingestion.chunkers import FixedSizeChunker, MarkdownHeaderChunker
from ingestion.loader import clean_markdown
from ingestion.schemas import Document


def test_clean_markdown_removes_frontmatter_and_comments() -> None:
    raw = """---
title: 'MergeTree Engine'
sidebar_position: 1
---
<!-- hidden comment -->

Main content here.
"""
    cleaned, title = clean_markdown(raw)
    assert title == "MergeTree Engine"
    assert "---" not in cleaned
    assert "hidden comment" not in cleaned
    assert "Main content here." in cleaned


def test_markdown_chunker_preserves_hierarchy() -> None:
    content = (
        "# MergeTree\nIntro text.\n"
        "## ReplacingMergeTree\nSpecific details about deduplication."
    )
    doc = Document(
        doc_id="engines/mergetree.md",
        title="MergeTree",
        content=content,
        source_url="https://clickhouse.com",
    )
    chunker = MarkdownHeaderChunker(chunk_size=128, chunk_overlap=16)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert "Context: MergeTree > ReplacingMergeTree" in chunks[1].text
    assert chunks[1].doc_id == "engines/mergetree.md"


def test_fixed_chunker_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=100)