import re
from pathlib import Path

from ingestion.schemas import Document


def clean_markdown(raw_text: str) -> tuple[str, str]:
    """Removes YAML frontmatter and HTML comments, extracts title if present."""
    title = ""
    frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw_text, flags=re.DOTALL)
    if frontmatter_match:
        fm_block = frontmatter_match.group(1)
        title_match = re.search(r"^title:\s*['\"]?(.*?)['\"]?\s*$", fm_block, flags=re.MULTILINE)
        if title_match:
            title = title_match.group(1).strip()
        raw_text = raw_text[frontmatter_match.end() :]

    # Remove HTML comments
    cleaned = re.sub(r"<!--.*?-->", "", raw_text, flags=re.DOTALL)
    # Collapse excessive newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if not title:
        h1_match = re.search(r"^#\s+(.+)$", cleaned, flags=re.MULTILINE)
        if h1_match:
            title = h1_match.group(1).strip()

    return cleaned, title


def load_clickhouse_docs(
    docs_dir: Path,
    subdirs: list[str] | None = None,
    min_chars: int = 200,
) -> list[Document]:
    """Loads markdown files from specified subdirectories of ClickHouse docs."""
    target_dirs = [docs_dir / sub for sub in subdirs] if subdirs else [docs_dir]
    documents: list[Document] = []

    for base_dir in target_dirs:
        if not base_dir.exists():
            continue
        for md_path in sorted(base_dir.rglob("*.md")):
            raw_text = md_path.read_text(encoding="utf-8", errors="ignore")
            cleaned_text, title = clean_markdown(raw_text)

            if len(cleaned_text) < min_chars:
                continue

            rel_path = md_path.relative_to(docs_dir).as_posix()
            url_slug = rel_path.removesuffix(".md").removesuffix("/index")
            source_url = f"https://clickhouse.com{url_slug.lstrip('/')}"

            documents.append(
                Document(
                    doc_id=rel_path,
                    title=title or md_path.stem,
                    content=cleaned_text,
                    source_url=source_url,
                )
            )

    return documents
