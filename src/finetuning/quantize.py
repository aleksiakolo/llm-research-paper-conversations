"""
src/finetuning/quantize.py
==========================
Quantization notes and a tokens/sec benchmark for the served model.

Why this file does NOT quantize anything itself
------------------------------------------------
The usual Python quantization paths (bitsandbytes INT8/INT4, GPTQ) target CUDA
GPUs and do not run on Apple Silicon (M3). So instead of pretending to quantize
here, this module (a) documents the tradeoffs so the decision is reviewable, and
(b) lets us empirically *measure* the model Ollama is already serving — Ollama
pulls GGUF weights that are quantized at download time (Q4_K_M by default), and
the practical question is "how fast and how good is that?", which a benchmark
answers better than re-quantizing ourselves.

FP16 vs INT8 vs INT4 — the tradeoff space
-----------------------------------------
Quantization stores weights in fewer bits, trading numerical precision for
memory and speed. The headline tradeoffs for a ~3B-parameter model:

  - FP16 (16-bit, "full" for inference):
      * Memory: highest — roughly 2 bytes/param (~6 GB for 3B).
      * Speed: memory-bandwidth bound; slowest to load and stream.
      * Quality: the reference. No quantization error.
      * Use when: you have the RAM/VRAM and need the best fidelity, or you are
        fine-tuning (LoRA math is happier in higher precision).

  - INT8 (8-bit):
      * Memory: ~half of FP16 (~3 GB for 3B).
      * Speed: noticeably faster — fewer bytes to move per token.
      * Quality: very close to FP16 for most tasks; small, usually-ignorable
        degradation. A safe default when memory is tight but quality matters.

  - INT4 (4-bit, e.g. Q4_K_M):
      * Memory: ~a quarter of FP16 (~2 GB for 3B) — fits comfortably on a laptop.
      * Speed: fastest; least memory traffic per token.
      * Quality: measurable degradation, especially on reasoning and long
        outputs, but modern schemes (K-quants) keep it surprisingly usable. The
        standard choice for local/edge deployment where the model has to fit.

Rule of thumb: drop precision until quality stops being acceptable, then step
back up one level. For a 3B assistant on a Mac, INT4 (Q4_K_M) is the typical
sweet spot; bump to Q5_K_M or INT8 if answers feel too lossy.

GGUF and what Ollama actually serves
------------------------------------
GGUF is the file format llama.cpp (and therefore Ollama) uses to store quantized
weights plus metadata in one file. Inside GGUF, quantization is named by scheme,
e.g. Q4_0, Q4_K_M, Q5_K_M, Q8_0. The "_K_M" variants are "K-quants" that mix bit
widths across tensors (keeping a few sensitive ones at higher precision) to claw
back quality at almost no memory cost. **Q4_K_M is the common default** — it is
what `ollama pull llama3.2:3b` gives you unless you ask for another tag. So when
we benchmark `llama3.2:3b` below, we are almost always benchmarking a Q4_K_M
model.

How to benchmark quantization
-----------------------------
The fair, simple comparison is throughput at fixed work: pull the same model at
different quantizations (e.g. `llama3.2:3b-instruct-q4_K_M`,
`...-q8_0`), then run an identical set of prompts through each and compare:

  - tokens/sec  = completion_tokens / wall_clock_seconds  (higher = faster)
  - latency     = wall_clock_seconds per request          (lower  = snappier)

and, separately, eye-ball or score output quality on the same prompts. Lower-bit
models should show higher tokens/sec and lower latency; the question is whether
their answers are still good enough. `benchmark_quantization` below collects the
speed half of that picture from a running Ollama server.
"""

import time

import requests

# Knowledge distillation is the *other* lever for shrinking a model. We can't
# fully run it here (no teacher API key wired up), so we keep the design as a
# documented constant the report and reviewer can reference.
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
            # Connection failed — _time_single_prompt already explained the fix.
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
        # Most commonly the server simply isn't up; give the exact fix.
        print("Ollama not reachable; run: ollama serve")
        return None

    elapsed = time.time() - start
    return _measure(response.json(), elapsed)


def _measure(body: dict, elapsed: float):
    """Compute (latency, tokens/sec) from a chat-completions response body."""
    usage = body.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    # Guard against divide-by-zero on an empty or instant response.
    tokens_per_sec = completion_tokens / elapsed if elapsed > 0 else 0.0
    return (elapsed, tokens_per_sec)


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean of `values`, or 0.0 when the list is empty."""
    if not values:
        return 0.0
    return sum(values) / len(values)
