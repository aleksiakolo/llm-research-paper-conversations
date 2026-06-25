"""Unit tests for src/evaluation/retrieval_metrics.py.

These exercise the plain-list IR metrics with exact, hand-computed values and
verify evaluate_retrieval() against a tiny duck-typed fake store. No real FAISS
or embedding model is loaded.
"""

from dataclasses import dataclass

from src.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k_one_relevant_of_three():
    assert precision_at_k(["a", "b", "c"], ["b"], 3) == 1 / 3


def test_precision_at_k_all_relevant():
    assert precision_at_k(["a", "b"], ["a", "b"], 2) == 1.0


def test_precision_at_k_none_relevant():
    assert precision_at_k(["a", "b", "c"], ["z"], 3) == 0.0


def test_precision_at_k_respects_k_cutoff():
    # Relevant id sits at position 3 but k=2, so it is not counted.
    assert precision_at_k(["a", "b", "c"], ["c"], 2) == 0.0


def test_recall_at_k_half_found():
    assert recall_at_k(["a", "b"], ["b", "d"], 2) == 0.5


def test_recall_at_k_no_relevant_ids_is_zero():
    assert recall_at_k(["a", "b", "c"], [], 3) == 0.0


def test_recall_at_k_all_relevant_found():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1.0


def test_recall_at_k_respects_k_cutoff():
    # Only "a" is within top-2; "c" (relevant) is beyond the cutoff.
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 2) == 0.5


def test_hit_at_k_present():
    assert hit_at_k(["a", "b", "c"], ["b"], 3) == 1.0


def test_hit_at_k_absent():
    assert hit_at_k(["a", "b", "c"], ["z"], 3) == 0.0


def test_hit_at_k_respects_k_cutoff():
    # Relevant id is at position 3 but only the top-2 are inspected.
    assert hit_at_k(["a", "b", "c"], ["c"], 2) == 0.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5


def test_reciprocal_rank_first_position():
    assert reciprocal_rank(["a", "b", "c"], ["a"]) == 1.0


def test_reciprocal_rank_none_relevant():
    assert reciprocal_rank(["a", "b", "c"], ["z"]) == 0.0


def test_ndcg_at_k_perfect_when_only_relevant_is_rank_one():
    assert ndcg_at_k(["a", "b", "c"], ["a"], 3) == 1.0


def test_ndcg_at_k_between_zero_and_one_when_lower_rank():
    score = ndcg_at_k(["a", "b", "c"], ["b"], 3)
    assert 0.0 < score < 1.0


def test_ndcg_at_k_zero_when_none_relevant():
    assert ndcg_at_k(["a", "b", "c"], ["z"], 3) == 0.0


@dataclass
class _FakeHit:
    """Minimal stand-in for whatever object a real store returns: only needs chunk_id."""

    chunk_id: str


class _FakeStore:
    """Duck-typed store whose .search(q, k) returns (obj_with_chunk_id, score) tuples."""

    def __init__(self, ranked_ids):
        self._ranked_ids = ranked_ids

    def search(self, query, k):
        # Descending scores so order is unambiguous; only chunk_id is consumed.
        return [
            (_FakeHit(chunk_id), float(len(self._ranked_ids) - i))
            for i, chunk_id in enumerate(self._ranked_ids[:k])
        ]


def test_evaluate_retrieval_returns_expected_metric_keys():
    store = _FakeStore(["a", "b", "c", "d", "e"])
    queries = [{"question": "what is a?", "relevant_chunk_ids": ["a"]}]

    result = evaluate_retrieval(queries, store, k_values=[1, 3, 5])

    for key in ("precision@1", "recall@5", "hit@3", "ndcg@5", "mrr"):
        assert key in result


def test_evaluate_retrieval_perfect_single_query():
    # Relevant id is the top hit, so every metric should be a perfect 1.0.
    store = _FakeStore(["a", "b", "c", "d", "e"])
    queries = [{"question": "q", "relevant_chunk_ids": ["a"]}]

    result = evaluate_retrieval(queries, store, k_values=[1, 5])

    assert result["precision@1"] == 1.0
    assert result["recall@5"] == 1.0
    assert result["hit@1"] == 1.0
    assert result["ndcg@5"] == 1.0
    assert result["mrr"] == 1.0


def test_evaluate_retrieval_averages_over_multiple_queries():
    # Query 1: relevant id at rank 1 -> RR 1.0. Query 2: at rank 2 -> RR 0.5.
    store = _FakeStore(["a", "b", "c", "d", "e"])
    queries = [
        {"question": "q1", "relevant_chunk_ids": ["a"]},
        {"question": "q2", "relevant_chunk_ids": ["b"]},
    ]

    result = evaluate_retrieval(queries, store, k_values=[1, 5])

    # MRR is the mean of 1.0 and 0.5.
    assert result["mrr"] == 0.75
    # precision@1: q1 hits (1.0), q2 misses (0.0) -> mean 0.5.
    assert result["precision@1"] == 0.5
    # Both relevant ids fall within the top-5, so hit@5 is perfect for both.
    assert result["hit@5"] == 1.0


def test_evaluate_retrieval_empty_queries_returns_empty_dict():
    store = _FakeStore(["a", "b", "c"])
    assert evaluate_retrieval([], store, k_values=[1, 3]) == {}
