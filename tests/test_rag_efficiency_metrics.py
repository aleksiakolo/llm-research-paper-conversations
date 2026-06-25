"""Tests for src/evaluation/rag_metrics.py and src/evaluation/efficiency_metrics.py.

These are pure n-gram heuristics and process measurements: no model, network, or
FAISS index is touched, so the suite is fully deterministic and fast.
"""

from src.evaluation.efficiency_metrics import get_memory_usage, measure_latency
from src.evaluation.rag_metrics import (
    compute_answer_grounding_rate,
    compute_context_utilization,
    compute_faithfulness,
)

# ---------------------------------------------------------------------------
# compute_faithfulness
# ---------------------------------------------------------------------------


def test_faithfulness_high_when_answer_copied_verbatim():
    context = (
        "Retrieval augmented generation reduces hallucination by grounding "
        "answers in retrieved source context rather than model memory."
    )
    # Two sentences lifted verbatim from the context -> every sentence faithful.
    answer = (
        "Retrieval augmented generation reduces hallucination by grounding "
        "answers in retrieved source context. It grounds answers in retrieved "
        "source context rather than model memory."
    )
    score = compute_faithfulness([answer], [context])
    assert isinstance(score, float)
    assert score > 0.5


def test_faithfulness_low_when_answer_invented():
    context = (
        "Retrieval augmented generation reduces hallucination by grounding "
        "answers in retrieved source context rather than model memory."
    )
    answer = (
        "Quantum chromodynamics describes the strong nuclear force. "
        "Tomatoes are botanically classified as fruit."
    )
    score = compute_faithfulness([answer], [context])
    assert isinstance(score, float)
    assert score < 0.5


def test_faithfulness_empty_answers_is_zero():
    assert compute_faithfulness([], []) == 0.0


def test_faithfulness_no_sentences_is_zero():
    # An answer with no .!? content produces no sentences -> 0.0 for that answer.
    assert compute_faithfulness([""], ["any context here"]) == 0.0


# ---------------------------------------------------------------------------
# compute_answer_grounding_rate
# ---------------------------------------------------------------------------


def test_grounding_rate_full_when_answer_is_prefix_of_context():
    rate = compute_answer_grounding_rate(
        ["the cat sat on the mat"], ["the cat sat on the mat today"]
    )
    assert rate == 1.0


def test_grounding_rate_zero_when_disjoint():
    rate = compute_answer_grounding_rate(
        ["completely unrelated invented sentence words"],
        ["the cat sat on the mat today"],
    )
    assert rate == 0.0


def test_grounding_rate_empty_answers_is_zero():
    assert compute_answer_grounding_rate([], []) == 0.0


def test_grounding_rate_fraction_across_multiple():
    answers = ["the cat sat on the mat", "something else entirely different here"]
    contexts = ["the cat sat on the mat today", "the cat sat on the mat today"]
    # First is fully grounded, second shares no 4-gram -> 1 of 2 grounded.
    assert compute_answer_grounding_rate(answers, contexts) == 0.5


# ---------------------------------------------------------------------------
# compute_context_utilization
# ---------------------------------------------------------------------------


def test_context_utilization_list_of_chunk_lists():
    answers = ["the cat sat on the mat"]
    contexts = [["the cat sat", "an entirely separate unrelated paragraph"]]
    score = compute_context_utilization(answers, contexts)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    # First chunk fully echoed, second not -> 0.5 utilization for the one answer.
    assert score == 0.5


def test_context_utilization_list_of_single_strings():
    answers = ["the cat sat on the mat"]
    contexts = ["the cat sat on the mat"]
    score = compute_context_utilization(answers, contexts)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    # Single string is treated as one chunk and is fully used -> 1.0.
    assert score == 1.0


def test_context_utilization_empty_answers_is_zero():
    assert compute_context_utilization([], []) == 0.0


def test_context_utilization_uses_sample_chunks(sample_chunks):
    # An answer echoing the Introduction chunk uses that chunk's text only.
    chunk_texts = [c.text for c in sample_chunks]
    answer = sample_chunks[0].text
    score = compute_context_utilization([answer], [chunk_texts])
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# measure_latency
# ---------------------------------------------------------------------------


def test_measure_latency_tuple_shape_keys_and_values():
    result = measure_latency(lambda p: (p, 0.01, 3), ["a", "b", "c"])
    expected_keys = {
        "mean_latency_s",
        "median_latency_s",
        "p95_latency_s",
        "p99_latency_s",
        "mean_tokens",
        "mean_tokens_per_second",
    }
    assert set(result.keys()) == expected_keys
    assert result["mean_tokens"] == 3.0
    assert result["mean_latency_s"] == 0.01
    assert result["median_latency_s"] == 0.01
    assert result["mean_tokens_per_second"] > 0
    # 3 tokens / 0.01 s = 300 tokens per second.
    assert result["mean_tokens_per_second"] == 300.0


def test_measure_latency_string_shape_self_times():
    # Non-tuple return: function self-times and counts whitespace tokens.
    result = measure_latency(lambda p: "one two three four", ["a", "b"])
    assert result["mean_tokens"] == 4.0
    assert result["mean_latency_s"] >= 0.0


def test_measure_latency_empty_prompts_returns_zeros():
    result = measure_latency(lambda p: (p, 0.01, 3), [])
    assert result["mean_latency_s"] == 0.0
    assert result["mean_tokens"] == 0.0
    assert result["mean_tokens_per_second"] == 0.0


# ---------------------------------------------------------------------------
# get_memory_usage
# ---------------------------------------------------------------------------


def test_get_memory_usage_positive_floats():
    mem = get_memory_usage()
    assert set(mem.keys()) == {"rss_mb", "vms_mb"}
    assert isinstance(mem["rss_mb"], float)
    assert isinstance(mem["vms_mb"], float)
    assert mem["rss_mb"] > 0
    assert mem["vms_mb"] > 0
