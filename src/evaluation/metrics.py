from evaluation.schemas import RetrievalMetrics


def compute_recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    """Returns 1.0 if at least one relevant document appears in top-k retrieved, else 0.0."""
    if not relevant_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    return 1.0 if any(doc_id in top_k for doc_id in relevant_doc_ids) else 0.0


def compute_reciprocal_rank(
    retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5
) -> float:
    """Returns 1 / rank (1-indexed) of the first relevant document in top-k, else 0.0."""
    relevant_set = set(relevant_doc_ids)
    seen: set[str] = set()
    unique_docs: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_docs.append(doc_id)

    for idx, doc_id in enumerate(unique_docs[:k], start=1):
        if doc_id in relevant_set:
            return 1.0 / idx
    return 0.0


def evaluate_retrieval_batch(
    results: list[tuple[list[str], list[str]]],
) -> RetrievalMetrics:
    """Evaluates a batch of (retrieved_doc_ids, relevant_doc_ids) pairs."""
    n = len(results)
    if n == 0:
        return RetrievalMetrics(
            recall_at_1=0.0, recall_at_3=0.0, recall_at_5=0.0, mrr_at_5=0.0, num_queries=0
        )

    r1 = sum(compute_recall_at_k(ret, rel, k=1) for ret, rel in results) / n
    r3 = sum(compute_recall_at_k(ret, rel, k=3) for ret, rel in results) / n
    r5 = sum(compute_recall_at_k(ret, rel, k=5) for ret, rel in results) / n
    mrr5 = sum(compute_reciprocal_rank(ret, rel, k=5) for ret, rel in results) / n

    return RetrievalMetrics(
        recall_at_1=round(r1, 4),
        recall_at_3=round(r3, 4),
        recall_at_5=round(r5, 4),
        mrr_at_5=round(mrr5, 4),
        num_queries=n,
    )
