"""Surface-overlap and embedding-based metrics for generated answers."""


def compute_bleu(predictions, references) -> dict:
    """Corpus BLEU at n-gram orders 1, 2, and 4, scaled to [0, 1]."""
    from sacrebleu.metrics.bleu import BLEU

    scores = {}
    # sacrebleu wants references as a list of reference-streams; one reference
    # per prediction means a single-element outer list: [references].
    for order, key in [(1, "bleu1"), (2, "bleu2"), (4, "bleu4")]:
        bleu = BLEU(max_ngram_order=order, effective_order=True)
        result = bleu.corpus_score(predictions, [references])
        scores[key] = result.score / 100
    return scores


def compute_rouge(predictions, references) -> dict:
    """Average ROUGE-1/2/L over all prediction-reference pairs."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    totals = {
        "rouge1_f": 0.0,
        "rouge1_precision": 0.0,
        "rouge1_recall": 0.0,
        "rouge2_f": 0.0,
        "rougeL_f": 0.0,
    }
    for pred, ref in zip(predictions, references, strict=False):
        result = scorer.score(ref, pred)
        totals["rouge1_f"] += result["rouge1"].fmeasure
        totals["rouge1_precision"] += result["rouge1"].precision
        totals["rouge1_recall"] += result["rouge1"].recall
        totals["rouge2_f"] += result["rouge2"].fmeasure
        totals["rougeL_f"] += result["rougeL"].fmeasure

    n = len(predictions) if predictions else 1
    return {key: total / n for key, total in totals.items()}


def compute_bertscore(predictions, references, model_type="distilbert-base-uncased") -> dict:
    """Mean BERTScore precision/recall/F1; zeros (with a warning) if it fails."""
    # Broad except so an offline eval (no weights on disk / no network) still
    # produces a full, if degraded, report instead of crashing the run.
    try:
        from typing import cast

        import torch
        from bert_score import score

        # bert_score is untyped; its inferred return type doesn't line up with
        # what it actually returns here (no return_hash / idf), so pin it down.
        P, R, F1 = cast(
            "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
            score(predictions, references, model_type=model_type, verbose=False),
        )
        return {
            "bertscore_precision": P.mean().item(),
            "bertscore_recall": R.mean().item(),
            "bertscore_f1": F1.mean().item(),
        }
    except Exception as error:
        print(f"[gen-eval] BERTScore unavailable ({error}); reporting zeros.")
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall": 0.0,
            "bertscore_f1": 0.0,
        }


def compute_exact_match(predictions, references) -> float:
    """Fraction of pairs that match exactly after lowercasing and trimming."""
    if not predictions:
        return 0.0
    matches = 0
    for pred, ref in zip(predictions, references, strict=False):
        if pred.strip().lower() == ref.strip().lower():
            matches += 1
    return matches / len(predictions)


def compute_token_f1(predictions, references) -> float:
    """Mean token-overlap F1 over all pairs (whitespace-tokenized, lowercased)."""
    if not predictions:
        return 0.0
    total_f1 = 0.0
    for pred, ref in zip(predictions, references, strict=False):
        total_f1 += _pair_token_f1(pred, ref)
    return total_f1 / len(predictions)


def _pair_token_f1(pred, ref) -> float:
    pred_tokens = pred.lower().split()
    ref_tokens = ref.lower().split()
    common = set(pred_tokens) & set(ref_tokens)

    precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
    recall = len(common) / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
