"""Tests for src/evaluation/generation_metrics.py.

Covers BLEU/ROUGE/exact-match/token-F1 surface metrics and the BERTScore
wrapper. BERTScore is exercised by monkeypatching the module-level
``bert_score.score`` (which the implementation imports lazily) so no model is
ever downloaded, and by forcing it to raise to verify the zeros fallback.
"""

import bert_score
import pytest
import torch

from src.evaluation.generation_metrics import (
    compute_bertscore,
    compute_bleu,
    compute_exact_match,
    compute_rouge,
    compute_token_f1,
)


def test_compute_bleu_identical_returns_keys_and_perfect_bleu1():
    result = compute_bleu(["the cat sat on the mat"], ["the cat sat on the mat"])

    assert set(result.keys()) == {"bleu1", "bleu2", "bleu4"}
    # Scaled to [0, 1]; an identical pair is a perfect match (allow tiny fp slop).
    assert result["bleu1"] == pytest.approx(1.0)
    assert result["bleu1"] <= 1.0 + 1e-9
    assert result["bleu2"] <= 1.0 + 1e-9
    assert result["bleu4"] <= 1.0 + 1e-9


def test_compute_bleu_disjoint_is_zero():
    result = compute_bleu(["the cat sat on the mat"], ["dogs run quickly outside"])
    assert result["bleu1"] == pytest.approx(0.0)


def test_compute_rouge_identical_returns_keys_and_perfect_rouge1():
    result = compute_rouge(["the cat sat on the mat"], ["the cat sat on the mat"])

    assert set(result.keys()) == {
        "rouge1_f",
        "rouge1_precision",
        "rouge1_recall",
        "rouge2_f",
        "rougeL_f",
    }
    assert result["rouge1_f"] == pytest.approx(1.0)
    assert result["rouge1_precision"] == pytest.approx(1.0)
    assert result["rouge1_recall"] == pytest.approx(1.0)
    assert result["rouge2_f"] == pytest.approx(1.0)
    assert result["rougeL_f"] == pytest.approx(1.0)


def test_compute_exact_match_case_insensitive_and_trimmed():
    assert compute_exact_match(["Hi there"], ["hi there"]) == 1.0
    assert compute_exact_match(["  Hi there  "], ["hi there"]) == 1.0


def test_compute_exact_match_mismatch_is_zero():
    assert compute_exact_match(["Hi there"], ["goodbye"]) == 0.0


def test_compute_exact_match_empty_is_zero():
    assert compute_exact_match([], []) == 0.0


def test_compute_token_f1_partial_overlap():
    # pred has 2 tokens, ref has 3, common = 2.
    # precision = 2/2 = 1.0, recall = 2/3, F1 = 2*1*(2/3)/(1+2/3) = 0.8.
    assert compute_token_f1(["the cat"], ["the cat sat"]) == pytest.approx(0.8)


def test_compute_token_f1_empty_is_zero():
    assert compute_token_f1([], []) == 0.0


def _fake_score(predictions, references, **kwargs):
    """Return three torch tensors mimicking bert_score.score's (P, R, F1)."""
    n = len(predictions)
    return (
        torch.tensor([0.9] * n),
        torch.tensor([0.8] * n),
        torch.tensor([0.85] * n),
    )


def test_compute_bertscore_uses_patched_score(monkeypatch):
    monkeypatch.setattr(bert_score, "score", _fake_score)

    result = compute_bertscore(["hello world"], ["hello there"])

    assert set(result.keys()) == {
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
    }
    assert result["bertscore_precision"] == pytest.approx(0.9)
    assert result["bertscore_recall"] == pytest.approx(0.8)
    assert result["bertscore_f1"] == pytest.approx(0.85)


def test_compute_bertscore_degrades_to_zeros_on_failure(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("model unavailable offline")

    monkeypatch.setattr(bert_score, "score", _boom)

    result = compute_bertscore(["hello world"], ["hello there"])

    assert result == {
        "bertscore_precision": 0.0,
        "bertscore_recall": 0.0,
        "bertscore_f1": 0.0,
    }
