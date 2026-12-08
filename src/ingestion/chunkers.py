import re
from abc import ABC, abstractmethod

import tiktoken

from ingestion.schemas import Chunk, Document


class BaseChunker(ABC):
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64, model_name: str = "gpt-4o"):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tiktoken.encoding_for_model(model_name)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    @abstractmethod
    def chunk_document(self, doc: Document) -> list[Chunk]:
        pass

    def chunk_corpus(self, documents: list[Document]) -> list[Chunk]:
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class FixedSizeChunker(BaseChunker):
    """Baseline strategy: splits text strictly by token windows with overlap."""

    def chunk_document(self, doc: Document) -> list[Chunk]:
        tokens = self.tokenizer.encode(doc.content)
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap

        for idx, start in enumerate(range(0, len(tokens), step)):
            window = tokens[start : start + self.chunk_size]
            if not window:
                break
            chunk_text = self.tokenizer.decode(window).strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::fixed_{idx}",
                    doc_id=doc.doc_id,
                    text=chunk_text,
                    metadata={
                        "strategy": "fixed",
                        "title": doc.title,
                        "source_url": doc.source_url,
                    },
                    token_count=len(window),
                )
            )
            if start + self.chunk_size >= len(tokens):
                break

        return chunks


class MarkdownHeaderChunker(BaseChunker):
    """Structure-aware strategy: splits by H1-H3 headers and prepends header breadcrumbs."""

    HEADER_PATTERN = re.compile(r"^(#{1,3})\s+(.+)$", flags=re.MULTILINE)

    def _split_by_headers(self, text: str, doc_title: str) -> list[tuple[str, str]]:
        """Returns list of (header_breadcrumb, section_text)."""
        matches = list(self.HEADER_PATTERN.finditer(text))
        if not matches:
            return [(doc_title, text)]

        sections: list[tuple[str, str]] = []
        header_stack: dict[int, str] = {1: doc_title}

        if matches[0].start() > 0:
            intro = text[: matches[0].start()].strip()
            if intro:
                sections.append((doc_title, intro))

        for i, match in enumerate(matches):
            level = len(match.group(1))
            header_title = match.group(2).strip()
            header_stack[level] = header_title
            for deeper in [lvl for lvl in header_stack if lvl > level]:
                del header_stack[deeper]

            breadcrumb = " > ".join(header_stack[lvl] for lvl in sorted(header_stack))
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()

            if body:
                sections.append((breadcrumb, body))

        return sections

    def chunk_document(self, doc: Document) -> list[Chunk]:
        sections = self._split_by_headers(doc.content, doc.title)
        chunks: list[Chunk] = []
        chunk_idx = 0

        for breadcrumb, body in sections:
            prefix = f"Context: {breadcrumb}\n\n"
            prefix_tokens = self.tokenizer.encode(prefix)
            available_tokens = max(64, self.chunk_size - len(prefix_tokens))
            step = max(32, available_tokens - self.chunk_overlap)

            body_tokens = self.tokenizer.encode(body)
            for start in range(0, len(body_tokens), step):
                window = body_tokens[start : start + available_tokens]
                if not window:
                    break
                full_text = prefix + self.tokenizer.decode(window).strip()
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::md_{chunk_idx}",
                        doc_id=doc.doc_id,
                        text=full_text,
                        metadata={
                            "strategy": "markdown_header",
                            "title": doc.title,
                            "section": breadcrumb,
                            "source_url": doc.source_url,
                        },
                        token_count=self.count_tokens(full_text),
                    )
                )
                chunk_idx += 1
                if start + available_tokens >= len(body_tokens):
                    break

        return chunks
