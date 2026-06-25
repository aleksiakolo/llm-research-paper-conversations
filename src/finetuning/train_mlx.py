"""
src/finetuning/train_mlx.py
===========================
Run LoRA fine-tuning of a small Llama model on Apple Silicon via mlx-lm.

Why this exists:
    We adapt a 4-bit quantized Llama-3.2-3B to our research-paper corpus using
    LoRA, which trains only a few low-rank adapter matrices instead of the full
    model — feasible on an M-series Mac's unified memory.

    mlx-lm exposes training only as a command-line tool, not a stable Python
    API, so the most robust integration is to shell out to `python -m mlx_lm
    lora ...` and stream its stdout. We parse the per-iteration loss lines out of
    that stream so the rest of the pipeline (plots, reports) gets structured
    numbers without depending on mlx-lm internals.

    IMPORTANT (mlx-lm 0.31.3): the LoRA layer-count flag is `--num-layers`, NOT
    the older `--lora-layers`, and the entrypoint is `python -m mlx_lm lora`
    (the legacy `python -m mlx_lm.lora` is deprecated). We map our config's
    `lora_layers` field onto `--num-layers` here.
"""

import json
import os
import platform
import re
import subprocess
import sys

# Loss lines from mlx-lm look like:
#   "Iter 10: Train loss 2.345, Learning Rate 1.000e-04, ..."
#   "Iter 10: Val loss 2.111, Val took 1.234s"
# We keep the patterns tolerant (re.search, no anchoring) because exact spacing
# and surrounding fields drift between mlx-lm releases.
_TRAIN_LOSS_RE = re.compile(r"Iter\s+(\d+):.*Train loss\s+([\d.]+)")
_VAL_LOSS_RE = re.compile(r"Val loss\s+([\d.]+)")


def run_mlx_finetuning(config, knowledge_base: str = "papers") -> tuple:
    """Fine-tune the base model with LoRA via mlx-lm, returning (dir, train_losses, val_losses)."""
    # MLX is Apple-Silicon only; on Intel/other we cannot train, so bail cleanly.
    if platform.processor() != "arm":
        print("MLX requires Apple Silicon. Skipping fine-tuning.")
        return (None, [], [])

    data_dir = os.path.dirname(config.finetune.train_file)
    if not _training_data_present(data_dir):
        print("No training data. Run: python cli/prepare_data.py --kb papers")
        return (None, [], [])

    output_dir = config.finetune.output_dir
    os.makedirs(output_dir, exist_ok=True)

    command = _build_command(config, data_dir, output_dir)
    print(f"[train_mlx] Launching LoRA fine-tuning for knowledge base '{knowledge_base}'.")
    print(f"[train_mlx] Command: {' '.join(command)}")

    return _run_and_parse(command, output_dir, config)


def _training_data_present(data_dir: str) -> bool:
    """Return True when both train.jsonl and valid.jsonl exist in data_dir."""
    train_ok = os.path.exists(os.path.join(data_dir, "train.jsonl"))
    valid_ok = os.path.exists(os.path.join(data_dir, "valid.jsonl"))
    return train_ok and valid_ok


def _build_command(config, data_dir: str, output_dir: str) -> list[str]:
    """Assemble the `python -m mlx_lm lora` argument list from the finetune config."""
    finetune = config.finetune
    # NOTE: `--num-layers` is the mlx-lm 0.31 flag for LoRA depth; our config
    # calls the same concept `lora_layers`, hence the deliberate name mapping.
    return [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        finetune.base_model,
        "--train",
        "--data",
        data_dir,
        "--iters",
        str(finetune.num_iterations),
        "--batch-size",
        str(finetune.batch_size),
        "--num-layers",
        str(finetune.lora_layers),
        "--learning-rate",
        str(finetune.learning_rate),
        "--steps-per-eval",
        str(finetune.save_every),
        "--save-every",
        str(finetune.save_every),
        "--adapter-path",
        output_dir,
    ]


def _run_and_parse(command: list[str], output_dir: str, config) -> tuple:
    """Stream the training subprocess, parse losses, persist logs, return results."""
    train_losses: list[float] = []
    val_losses: list[float] = []
    log_lines: list[str] = []

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError:
        # mlx_lm not importable as a module — surface the fix, not a stack trace.
        print("[train_mlx] Could not launch mlx_lm. Is mlx-lm installed in this env?")
        print("[train_mlx] Fix: install mlx-lm and retry (do not run training without it).")
        return (None, [], [])

    # Read line-by-line so the user sees live progress and we capture every line.
    for raw_line in process.stdout:
        line = raw_line.rstrip("\n")
        print(line)
        log_lines.append(line)
        _parse_loss_line(line, train_losses, val_losses)

    process.wait()

    _write_outputs(output_dir, log_lines, train_losses, val_losses, config)
    _report_result(process.returncode, output_dir, log_lines)
    return (output_dir, train_losses, val_losses)


def _parse_loss_line(line: str, train_losses: list[float], val_losses: list[float]) -> None:
    """Append any train/val loss found in `line` to the matching list."""
    train_match = _TRAIN_LOSS_RE.search(line)
    if train_match:
        train_losses.append(float(train_match.group(2)))
        return

    val_match = _VAL_LOSS_RE.search(line)
    if val_match:
        val_losses.append(float(val_match.group(1)))


def _write_outputs(
    output_dir: str,
    log_lines: list[str],
    train_losses: list[float],
    val_losses: list[float],
    config,
) -> None:
    """Persist the full training log and a structured losses JSON to output_dir."""
    log_path = os.path.join(output_dir, "training_log.txt")
    with open(log_path, "w") as handle:
        handle.write("\n".join(log_lines) + "\n")

    finetune = config.finetune
    losses_payload = {
        "training_losses": train_losses,
        "val_losses": val_losses,
        "config_used": {
            "base_model": finetune.base_model,
            "num_iterations": finetune.num_iterations,
            "batch_size": finetune.batch_size,
            "lora_layers": finetune.lora_layers,
            "learning_rate": finetune.learning_rate,
            "save_every": finetune.save_every,
        },
    }
    losses_path = os.path.join(output_dir, "training_losses.json")
    with open(losses_path, "w") as handle:
        json.dump(losses_payload, handle, indent=2)

    print(f"[train_mlx] Wrote log -> {log_path}")
    print(f"[train_mlx] Wrote losses -> {losses_path}")


def _report_result(returncode: int, output_dir: str, log_lines: list[str]) -> None:
    """Print a success or failure summary based on the subprocess return code."""
    if returncode == 0:
        print(f"Fine-tuning complete. Adapter at {output_dir}")
        return

    # On failure the most useful signal is the tail of the log, so show it.
    print(f"[train_mlx] Fine-tuning FAILED (exit code {returncode}).")
    tail = log_lines[-5:] if len(log_lines) > 5 else log_lines
    for line in tail:
        print(f"  | {line}")
    print(
        "[train_mlx] Hint: check the model name, that the data dir holds "
        "train.jsonl/valid.jsonl, and available memory."
    )
