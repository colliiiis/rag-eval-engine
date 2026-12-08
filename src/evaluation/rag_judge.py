import json
import re

from openai import OpenAI
from pydantic import BaseModel, Field

from config import settings
from retrieval.schemas import RetrievedChunk


class JudgeResult(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial AI quality evaluator auditing a RAG system for hallucinations.\n"
    "Evaluate the Generated Answer against the Retrieved Context and Ground Truth Answer.\n"
    "Score two metrics from 0.0 to 1.0:\n"
    "1. faithfulness: 1.0 if EVERY claim in Generated Answer is directly supported by Retrieved "
    "Context (or if the model honestly refuses due to missing info). 0.0 if it invents facts.\n"
    "2. answer_relevance: 1.0 if Generated Answer accurately and completely answers the Question "
    "matching the key facts of Ground Truth Answer. 0.0 if wrong or unhelpful.\n"
    'Return ONLY valid JSON: {"faithfulness": float, "answer_relevance": float, "reason": "short"}'
)


def _parse_json(raw: str) -> dict[str, object]:
    match = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in judge response: {raw[:120]}")
    return dict(json.loads(match.group(0)))


class RAGJudge:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.llm_model
        self.client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    def evaluate(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> JudgeResult:
        context_text = "\n\n".join(c.chunk.text for c in retrieved_chunks)
        user_msg = (
            f"Question: {question}\n\n"
            f"Ground Truth Answer: {ground_truth}\n\n"
            f"Retrieved Context:\n{context_text[:6000]}\n\n"
            f"Generated Answer: {answer}"
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        raw = completion.choices[0].message.content or ""
        return JudgeResult.model_validate(_parse_json(raw))
