"""LoRA fine-tuning of a small Llama model on Apple Silicon via mlx-lm."""

import json
import os
import platform
import re
import subprocess
import sys

# mlx-lm only exposes training via its CLI, so we shell out and parse the
# per-iteration loss lines out of stdout. Patterns stay loose (re.search, no
# anchoring) because field spacing drifts between releases.
_TRAIN_LOSS_RE = re.compile(r"Iter\s+(\d+):.*Train loss\s+([\d.]+)")
_VAL_LOSS_RE = re.compile(r"Val loss\s+([\d.]+)")


def run_mlx_finetuning(config, knowledge_base: str = "papers") -> tuple:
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
    train_ok = os.path.exists(os.path.join(data_dir, "train.jsonl"))
    valid_ok = os.path.exists(os.path.join(data_dir, "valid.jsonl"))
    return train_ok and valid_ok


def _build_command(config, data_dir: str, output_dir: str) -> list[str]:
    finetune = config.finetune
    # mlx-lm 0.31 names the LoRA depth flag `--num-layers`; our config calls the
    # same thing `lora_layers`.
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
        print("[train_mlx] Could not launch mlx_lm. Is mlx-lm installed in this env?")
        print("[train_mlx] Fix: install mlx-lm and retry (do not run training without it).")
        return (None, [], [])

    assert process.stdout is not None  # guaranteed by stdout=subprocess.PIPE above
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
    if returncode == 0:
        print(f"Fine-tuning complete. Adapter at {output_dir}")
        return

    print(f"[train_mlx] Fine-tuning FAILED (exit code {returncode}).")
    tail = log_lines[-5:] if len(log_lines) > 5 else log_lines
    for line in tail:
        print(f"  | {line}")
    print(
        "[train_mlx] Hint: check the model name, that the data dir holds "
        "train.jsonl/valid.jsonl, and available memory."
    )
