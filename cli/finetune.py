"""Run LoRA fine-tuning of Llama 3.2 3B via MLX on Apple Silicon.

Shells out to mlx_lm's Metal-accelerated LoRA trainer and saves a small adapter
plus loss curves. On non-Apple-Silicon machines it reports that and skips.

    python cli/finetune.py
"""

import argparse
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.finetuning.train_mlx import run_mlx_finetuning


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune via MLX LoRA.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--kb", default="papers")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir, train_losses, val_losses = run_mlx_finetuning(config, args.kb)

    if output_dir is None:
        print("Fine-tuning did not run (see message above).")
        return

    print(f"\nAdapter + logs in {output_dir}")
    print(f"Captured {len(train_losses)} train-loss points and {len(val_losses)} val-loss points.")
    print("Plot the curves with: python cli/plot_training.py")


if __name__ == "__main__":
    main()
