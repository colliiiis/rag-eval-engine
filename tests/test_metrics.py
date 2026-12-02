from evaluation.metrics import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_retrieval_batch,
)


def test_recall_and_mrr_deduplicates_chunks_from_same_doc() -> None:
   
    retrieved = ["doc_a.md", "doc_a.md", "doc_b.md", "doc_c.md"]
    relevant = ["doc_b.md"]

    assert compute_recall_at_k(retrieved, relevant, k=1) == 0.0
    assert compute_recall_at_k(retrieved, relevant, k=3) == 1.0
    
    assert compute_reciprocal_rank(retrieved, relevant, k=5) == 0.5


def test_evaluate_retrieval_batch() -> None:
    batch = [
        (["doc_1.md", "doc_2.md"], ["doc_1.md"]),  # R@1=1, MRR=1.0
        (["doc_3.md", "doc_2.md"], ["doc_2.md"]),  # R@1=0, R@3=1, MRR=0.5
    ]
    metrics = evaluate_retrieval_batch(batch)
    assert metrics.recall_at_1 == 0.5
    assert metrics.recall_at_3 == 1.0
    assert metrics.mrr_at_5 == 0.75
    assert metrics.num_queries == 2