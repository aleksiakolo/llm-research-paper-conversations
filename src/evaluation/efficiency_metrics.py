"""
src/evaluation/efficiency_metrics.py
====================================
Latency, throughput, and memory measurements for the generation stack.

Why this exists:
    A model that answers well but takes ten seconds per query is unusable in a
    conversation. Quality metrics live elsewhere; this module captures the cost
    side — wall-clock latency (mean and tail percentiles), tokens-per-second
    throughput, and process memory — so we can compare a base model against a
    fine-tuned or quantized one on the same footing.

    measure_latency is tolerant of two generate_fn shapes so callers don't have to
    instrument timing themselves if their function already returns it.
"""

import os
import time

import numpy as np
import psutil


def measure_latency(generate_fn, prompts) -> dict:
    """Run generate_fn over prompts and summarize latency and throughput.

    generate_fn(prompt) may return (answer, elapsed, tokens) or just an answer;
    in the latter case we time the call ourselves and count whitespace tokens.
    """
    latencies = []
    token_counts = []

    for prompt in prompts:
        elapsed, tokens = _run_one(generate_fn, prompt)
        latencies.append(elapsed)
        token_counts.append(tokens)

    return _summarize_latency(latencies, token_counts)


def _run_one(generate_fn, prompt):
    """Call generate_fn for one prompt; return (elapsed_seconds, token_count)."""
    start = time.perf_counter()
    result = generate_fn(prompt)
    self_timed = time.perf_counter() - start

    # If the function already reports timing/tokens, trust it; otherwise fall back
    # to our own measurement and a whitespace token count.
    if isinstance(result, tuple):
        answer, elapsed, tokens = result
        return elapsed, tokens
    return self_timed, len(result.split())


def _summarize_latency(latencies, token_counts) -> dict:
    """Aggregate per-call latencies and token counts into summary statistics."""
    if not latencies:
        print("[efficiency] No prompts measured; returning zeros.")
        return {
            "mean_latency_s": 0.0,
            "median_latency_s": 0.0,
            "p95_latency_s": 0.0,
            "p99_latency_s": 0.0,
            "mean_tokens": 0.0,
            "mean_tokens_per_second": 0.0,
        }

    latencies = np.array(latencies, dtype=float)
    mean_latency = float(np.mean(latencies))
    mean_tokens = float(np.mean(token_counts))
    # Throughput from the per-call means; guard the degenerate zero-latency case.
    tps = mean_tokens / mean_latency if mean_latency > 0 else 0.0

    return {
        "mean_latency_s": mean_latency,
        "median_latency_s": float(np.median(latencies)),
        "p95_latency_s": float(np.percentile(latencies, 95)),
        "p99_latency_s": float(np.percentile(latencies, 99)),
        "mean_tokens": mean_tokens,
        "mean_tokens_per_second": tps,
    }


def get_memory_usage() -> dict:
    """Return this process's resident and virtual memory in megabytes."""
    process = psutil.Process(os.getpid())
    mi = process.memory_info()
    # Use decimal megabytes (1e6) to match how RAM is usually reported in reports.
    return {"rss_mb": mi.rss / 1e6, "vms_mb": mi.vms / 1e6}
