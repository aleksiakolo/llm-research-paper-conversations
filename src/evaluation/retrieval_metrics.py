"""Ranking-quality metrics for the FAISS retriever."""

import numpy as np


def precision_at_k(retrieved_ids, relevant_ids, k) -> float:
    top_k = retrieved_ids[:k]
    relevant = set(relevant_ids)
    return sum(1 for r in top_k if r in relevant) / k


def recall_at_k(retrieved_ids, relevant_ids, k) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant = set(relevant_ids)
    return sum(1 for r in top_k if r in relevant) / len(relevant_ids)


def hit_at_k(retrieved_ids, relevant_ids, k) -> float:
    relevant = set(relevant_ids)
    return 1.0 if any(r in relevant for r in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids, relevant_ids) -> float:
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k) -> float:
    """Normalized discounted cumulative gain at k with binary relevance."""
    relevant = set(relevant_ids)
    dcg = sum(1.0 / np.log2(i + 1) for i, d in enumerate(retrieved_ids[:k], 1) if d in relevant)
    ideal_count = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_count + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(queries, store, k_values) -> dict:
    """Average retrieval metrics over judged queries against a store.

    Each query is {"question": str, "relevant_chunk_ids": [str]}.
    """
    if not queries:
        print("[retrieval-eval] No queries provided; nothing to evaluate.")
        return {}

    fetch_k = max(k_values)
    sums = {}
    mrr_total = 0.0

    for query in queries:
        question = query["question"]
        relevant_ids = query.get("relevant_chunk_ids", [])
        results = store.search(question, fetch_k)
        retrieved_ids = [chunk.chunk_id for chunk, _ in results]

        _accumulate_query_scores(sums, retrieved_ids, relevant_ids, k_values)
        mrr_total += reciprocal_rank(retrieved_ids, relevant_ids)

    n = len(queries)
    averaged = {name: total / n for name, total in sums.items()}
    averaged["mrr"] = mrr_total / n

    _print_retrieval_summary(averaged, k_values, n)
    return averaged


def _accumulate_query_scores(sums, retrieved_ids, relevant_ids, k_values) -> None:
    for k in k_values:
        sums[f"precision@{k}"] = sums.get(f"precision@{k}", 0.0) + precision_at_k(
            retrieved_ids, relevant_ids, k
        )
        sums[f"recall@{k}"] = sums.get(f"recall@{k}", 0.0) + recall_at_k(
            retrieved_ids, relevant_ids, k
        )
        sums[f"hit@{k}"] = sums.get(f"hit@{k}", 0.0) + hit_at_k(retrieved_ids, relevant_ids, k)
        sums[f"ndcg@{k}"] = sums.get(f"ndcg@{k}", 0.0) + ndcg_at_k(retrieved_ids, relevant_ids, k)


def _print_retrieval_summary(averaged, k_values, n) -> None:
    print(f"[retrieval-eval] Averaged over {n} queries:")
    for k in k_values:
        print(
            f"  k={k:<3} "
            f"P={averaged[f'precision@{k}']:.3f} "
            f"R={averaged[f'recall@{k}']:.3f} "
            f"Hit={averaged[f'hit@{k}']:.3f} "
            f"NDCG={averaged[f'ndcg@{k}']:.3f}"
        )
    print(f"  MRR={averaged['mrr']:.3f}")
