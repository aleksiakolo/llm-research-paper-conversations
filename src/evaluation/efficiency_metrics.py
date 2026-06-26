"""Latency, throughput, and memory measurements for the generation stack."""

import os
import time

import numpy as np
import psutil


def measure_latency(generate_fn, prompts) -> dict:
    latencies = []
    token_counts = []

    for prompt in prompts:
        elapsed, tokens = _run_one(generate_fn, prompt)
        latencies.append(elapsed)
        token_counts.append(tokens)

    return _summarize_latency(latencies, token_counts)


def _run_one(generate_fn, prompt):
    start = time.perf_counter()
    result = generate_fn(prompt)
    self_timed = time.perf_counter() - start

    # generate_fn may already report (answer, elapsed, tokens); otherwise time it
    # ourselves and fall back to a whitespace token count.
    if isinstance(result, tuple):
        answer, elapsed, tokens = result
        return elapsed, tokens
    return self_timed, len(result.split())


def _summarize_latency(latencies, token_counts) -> dict:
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
    process = psutil.Process(os.getpid())
    mi = process.memory_info()
    # Decimal megabytes (1e6) to match how RAM is normally reported.
    return {"rss_mb": mi.rss / 1e6, "vms_mb": mi.vms / 1e6}
