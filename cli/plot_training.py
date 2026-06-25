"""
cli/plot_training.py
====================
Plot LoRA train + validation loss over iterations from a training log.

Why it exists:
    Turns an mlx-lm training log (live or final) into a single train/validation
    loss-over-iterations figure. Works mid-training (point it at the streaming log)
    or after training (defaults to the adapter's persisted training_log.txt).

Usage:
    python cli/plot_training.py                          # adapter's training_log.txt
    python cli/plot_training.py --log /tmp/finetune_ophth.log
    python cli/plot_training.py --out results/training_curves.png
"""

import argparse
import os
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.finetuning.loss_plot import parse_training_log, plot_training_curves


def main() -> None:
    """Parse args, read the training log, and render the loss-over-iters figure."""
    parser = argparse.ArgumentParser(description="Plot LoRA train/val loss over iterations.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--log", default=None, help="Path to a training log (defaults to adapter's)."
    )
    parser.add_argument("--out", default="results/training_curves.png")
    args = parser.parse_args()

    config = load_config(args.config)
    log_path = args.log or os.path.join(config.finetune.output_dir, "training_log.txt")
    if not os.path.exists(log_path):
        print(f"No training log at {log_path}. Run cli/finetune.py first, or pass --log.")
        return

    parsed = parse_training_log(log_path)
    title = (
        f"LoRA fine-tuning loss — rank {config.finetune.lora_rank}, "
        f"{config.finetune.lora_layers} layers, {config.finetune.num_iterations} iters"
    )
    if plot_training_curves(parsed, args.out, title=title):
        print(f"Done. Open {args.out}")


if __name__ == "__main__":
    main()
