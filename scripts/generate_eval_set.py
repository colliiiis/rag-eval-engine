import json
import random
import re
import time
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel

from config import settings
from evaluation.schemas import EvalSample
from ingestion.schemas import Document


class GeneratedQA(BaseModel):
    question: str
    ground_truth_answer: str
    evidence_quote: str


SYSTEM_PROMPT = (
    "You are a Senior Database Engineer creating a benchmark dataset for ClickHouse docs.\n"
    "Given a documentation page, generate ONE specific, non-trivial technical question.\n"
    "Rules:\n"
    "1. Question must be self-contained (mention ClickHouse or the feature/engine name; "
    "do NOT say 'according to the document').\n"
    "2. The answer must be strictly grounded in the provided text.\n"
    "3. Return ONLY valid JSON with exact keys: "
    '"question", "ground_truth_answer", "evidence_quote".'
)


def extract_json_object(raw: str) -> dict[str, str]:
    """Extracts JSON object even if the LLM wraps it in markdown code blocks."""
    cleaned = raw.strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in response: {raw[:120]}")
    return dict(json.loads(match.group(0)))


def main(target_count: int = 80, seed: int = 42) -> None:
    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise ValueError("Please set a valid LLM_API_KEY in your .env file first!")

    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    docs_path = Path("data/processed/documents.jsonl")
    documents = [Document.model_validate_json(line) for line in docs_path.open(encoding="utf-8")]

    candidates = [
        d
        for d in documents
        if 800 <= len(d.content) <= 12000
        and not d.doc_id.startswith(("_snippets/", "_clients/", "home_links/"))
    ]
    random.seed(seed)
    selected_docs = random.sample(candidates, min(target_count, len(candidates)))

    out_path = Path("data/processed/eval_dataset.json")
    samples: list[EvalSample] = []

    for idx, doc in enumerate(selected_docs, start=1):
        try:
            completion = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Document Title: {doc.title}\nDoc ID: {doc.doc_id}\n\n"
                            f"Content:\n{doc.content[:6000]}"
                        ),
                    },
                ],
                temperature=0.2,
            )
            content = completion.choices[0].message.content or ""
            parsed = GeneratedQA.model_validate(extract_json_object(content))

            category = doc.doc_id.split("/")[0] if "/" in doc.doc_id else "general"
            samples.append(
                EvalSample(
                    question_id=f"q_{idx:03d}",
                    question=parsed.question,
                    ground_truth_answer=parsed.ground_truth_answer,
                    relevant_doc_ids=[doc.doc_id],
                    evidence_quote=parsed.evidence_quote,
                    category=category,
                )
            )
            print(f"[{idx}/{len(selected_docs)}] OK ({category}): {parsed.question[:70]}...")
            time.sleep(0.4)
        except Exception as exc:
            print(f"[{idx}/{len(selected_docs)}] Skipped {doc.doc_id}: {exc}")

    out_path.write_text(
        json.dumps([s.model_dump() for s in samples], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved {len(samples)} evaluation samples to {out_path}")


if __name__ == "__main__":
    main()