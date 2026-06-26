"""Tokens/sec benchmark for the model Ollama is already serving.

The usual Python quantization paths (bitsandbytes, GPTQ) target CUDA and don't
run on Apple Silicon. Ollama pulls GGUF weights that are already quantized at
download time (Q4_K_M by default), so rather than re-quantize here we just
measure what's being served.
"""

import time

import requests

# Distillation would need a teacher API (e.g. GPT-4) we don't have a key for,
# so we keep the design as a documented constant rather than a half-built pipeline.
DISTILLATION_NOTE = """
Knowledge Distillation (design note)
====================================
What it is:
    Distillation trains a small "student" model to imitate a large, capable
    "teacher" model. Instead of (or in addition to) learning from raw text, the
    student learns from the teacher's outputs — its answers and, ideally, its
    output probability distribution — so the student absorbs the teacher's
    behavior at a fraction of the size and cost.

Why we don't fully implement it here:
    A strong teacher (e.g. GPT-4) is only reachable through a paid API, and this
    project is not configured with an OpenAI API key. Without a teacher we can't
    generate teacher labels, so we stop at documenting the approach rather than
    shipping a half-working pipeline.

How synthetic-Q&A distillation would work if a key were available:
    1. For each document chunk, prompt the teacher (GPT-4) to generate several
       high-quality question/answer pairs grounded in that chunk's text.
    2. Collect those pairs into a chat-format JSONL dataset (same shape as
       data_prep.py emits), where the teacher's answers are the targets.
    3. Fine-tune the small student (our Llama-3.2-3B) on that dataset with the
       existing LoRA pipeline (train_mlx.py).
    The student thereby learns the teacher's grounded answering style and
    domain knowledge, without us hand-writing a single Q&A pair.
"""


def benchmark_quantization(
    model_name: str,
    test_prompts: list[str],
    base_url: str = "http://localhost:11434/v1",
) -> dict:
    """Measure per-prompt latency and tokens/sec for `model_name` via an Ollama endpoint."""
    quant_note = (
        "Ollama serves GGUF weights; llama3.2:3b defaults to Q4_K_M (4-bit "
        "K-quant). Tokens/sec below reflect that quantization unless a different "
        "tag was pulled."
    )

    latencies: list[float] = []
    throughputs: list[float] = []

    print(f"[quantize] Benchmarking '{model_name}' over {len(test_prompts)} prompts ...")
    for prompt in test_prompts:
        result = _time_single_prompt(model_name, prompt, base_url)
        if result is None:
            return {
                "model": model_name,
                "note": "Ollama not reachable",
                "quantization_note": quant_note,
            }
        latency, tokens_per_sec = result
        latencies.append(latency)
        throughputs.append(tokens_per_sec)

    return {
        "model": model_name,
        "quantization_note": quant_note,
        "mean_latency": _mean(latencies),
        "mean_tokens_per_sec": _mean(throughputs),
    }


def _time_single_prompt(model_name: str, prompt: str, base_url: str):
    """Send one chat request, returning (latency_seconds, tokens_per_sec) or None on failure."""
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
    }

    start = time.time()
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        print("Ollama not reachable; run: ollama serve")
        return None

    elapsed = time.time() - start
    return _measure(response.json(), elapsed)


def _measure(body: dict, elapsed: float):
    usage = body.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0.0
    return (elapsed, tokens_per_sec)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
