"""
src/evaluation/evaluator.py
===========================
The orchestrator that runs a full evaluation of one experiment end to end.

Why this exists:
    The individual metric modules each answer one narrow question. This module is
    the conductor: given a set of Q&A pairs and either a LangChain RetrievalQA
    chain or a plain callable, it drives generation, gathers predictions /
    references / contexts / latencies, runs every metric family over them, writes
    a single evaluation.json, and prints a readable scoreboard.

    It is deliberately tolerant of how the answer arrives (chain.invoke vs. a
    callable returning a tuple or bare string) so callers can plug in a base
    model, a fine-tuned model, or a full RAG chain without changing this file.
"""

import json
import os
import time

import numpy as np

from src.evaluation.generation_metrics import (
    compute_bertscore,
    compute_bleu,
    compute_exact_match,
    compute_rouge,
    compute_token_f1,
)
from src.evaluation.rag_metrics import (
    compute_answer_grounding_rate,
    compute_context_utilization,
    compute_faithfulness,
)


def run_full_evaluation(config, experiment_name, qa_pairs, chain_or_fn) -> dict:
    """Generate answers for qa_pairs, score every metric family, and persist them.

    chain_or_fn is either a LangChain-style object with .invoke or a callable; in
    both cases we normalize its output to (answer, latency, context_chunks).
    """
    print(f"[evaluator] Running '{experiment_name}' over {len(qa_pairs)} Q&A pairs...")

    collected = _generate_all_answers(qa_pairs, chain_or_fn)

    generation = _compute_generation_metrics(config, collected)
    rag = _compute_rag_metrics(collected)
    efficiency = _compute_efficiency(collected["latencies"])

    results = {
        "experiment": experiment_name,
        "n": len(qa_pairs),
        "generation": generation,
        "rag": rag,
        "efficiency": efficiency,
        "raw_predictions": collected["raw"],
    }

    _save_results(config, experiment_name, results)
    print_evaluation_summary(results)
    return results


def _generate_all_answers(qa_pairs, chain_or_fn) -> dict:
    """Produce an answer for each pair and gather the per-item data we need."""
    predictions, references, latencies = [], [], []
    contexts_joined, chunk_lists, raw = [], [], []

    for pair in qa_pairs:
        question = pair["question"]
        reference = pair["reference_answer"]
        answer, elapsed, context_chunks = _get_answer(chain_or_fn, question)

        predictions.append(answer)
        references.append(reference)
        latencies.append(elapsed)
        chunk_lists.append(context_chunks)
        joined = "\n".join(context_chunks)
        contexts_joined.append(joined)
        raw.append(
            {
                "question": question,
                "reference": reference,
                "prediction": answer,
                "latency": elapsed,
                "contexts": joined,
            }
        )

    return {
        "predictions": predictions,
        "references": references,
        "latencies": latencies,
        "contexts_joined": contexts_joined,
        "chunk_lists": chunk_lists,
        "raw": raw,
    }


def _get_answer(chain_or_fn, question):
    """Return (answer, elapsed_seconds, context_chunks) from chain or callable."""
    # LangChain RetrievalQA exposes .invoke({"query": ...}); we time the call and
    # pull both the answer text and the source-document page contents.
    if hasattr(chain_or_fn, "invoke"):
        start = time.perf_counter()
        res = chain_or_fn.invoke({"query": question})
        elapsed = time.perf_counter() - start
        answer = res.get("result") or res.get("answer") or ""
        source_docs = res.get("source_documents", [])
        context_chunks = [doc.page_content for doc in source_docs]
        return answer, elapsed, context_chunks

    # Otherwise it's a plain callable that may return a 3-tuple, a 2-tuple, or a
    # bare answer string. Normalize all three to a common shape.
    start = time.perf_counter()
    result = chain_or_fn(question)
    self_timed = time.perf_counter() - start
    return _normalize_callable_result(result, self_timed)


def _normalize_callable_result(result, self_timed):
    """Coerce a callable's varied return shapes into (answer, elapsed, chunks)."""
    if isinstance(result, tuple):
        if len(result) == 3:
            answer, elapsed, context_chunks = result
            return answer, elapsed, list(context_chunks)
        if len(result) == 2:
            answer, elapsed = result
            return answer, elapsed, []
    # Bare string (or anything else): time it ourselves, no context available.
    return result, self_timed, []


def _compute_generation_metrics(config, collected) -> dict:
    """Run all reference-based generation metrics and merge them into one dict."""
    predictions = collected["predictions"]
    references = collected["references"]

    metrics = {}
    metrics.update(compute_bleu(predictions, references))
    metrics.update(compute_rouge(predictions, references))
    metrics.update(
        compute_bertscore(predictions, references, model_type=config.eval.bertscore_model)
    )
    metrics["exact_match"] = compute_exact_match(predictions, references)
    metrics["token_f1"] = compute_token_f1(predictions, references)
    return metrics


def _compute_rag_metrics(collected):
    """Compute grounding metrics when any context was retrieved, else None."""
    contexts_joined = collected["contexts_joined"]
    # If no item produced context (e.g. a no-retrieval base model), grounding
    # metrics are meaningless, so we report null rather than misleading zeros.
    if not any(contexts_joined):
        return None

    answers = collected["predictions"]
    return {
        "faithfulness": compute_faithfulness(answers, contexts_joined),
        "grounding_rate": compute_answer_grounding_rate(answers, contexts_joined),
        "context_utilization": compute_context_utilization(answers, collected["chunk_lists"]),
    }


def _compute_efficiency(latencies) -> dict:
    """Summarize collected per-item latencies into mean and p95 seconds."""
    if not latencies:
        return {"mean_latency_s": 0.0, "p95_latency_s": 0.0}
    latencies = np.array(latencies, dtype=float)
    return {
        "mean_latency_s": float(np.mean(latencies)),
        "p95_latency_s": float(np.percentile(latencies, 95)),
    }


def _save_results(config, experiment_name, results) -> None:
    """Persist the results dict to results/{experiment_name}/evaluation.json."""
    out_dir = f"{config.eval.results_dir}/{experiment_name}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/evaluation.json"
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"[evaluator] Saved results -> {out_path}")


def print_evaluation_summary(results) -> None:
    """Print an aligned scoreboard of headline metrics, using 'n/a' for missing."""
    generation = results.get("generation", {})
    rag = results.get("rag") or {}
    efficiency = results.get("efficiency", {})

    # (label, value) rows; pulling each value defensively so a partial run still
    # prints a clean table instead of raising a KeyError.
    rows = [
        ("BLEU-1", generation.get("bleu1")),
        ("BLEU-4", generation.get("bleu4")),
        ("ROUGE-1 F1", generation.get("rouge1_f")),
        ("ROUGE-L F1", generation.get("rougeL_f")),
        ("BERTScore F1", generation.get("bertscore_f1")),
        ("Token F1", generation.get("token_f1")),
        ("Faithfulness", rag.get("faithfulness")),
        ("Grounding Rate", rag.get("grounding_rate")),
        ("Mean Latency", efficiency.get("mean_latency_s")),
    ]

    print(
        f"\n=== Evaluation summary: {results.get('experiment', '?')} (n={results.get('n', 0)}) ==="
    )
    for label, value in rows:
        shown = f"{value:.4f}" if isinstance(value, (int, float)) else "n/a"
        print(f"  {label:<16} {shown}")
    print()
