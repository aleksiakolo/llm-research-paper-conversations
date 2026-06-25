"""
cli/finetune.py
===============
Run LoRA fine-tuning of Llama 3.2 3B via MLX on Apple Silicon.

Why it exists:
    This is the "fine-tuned" leg of the experiment. It shells out to mlx_lm's
    LoRA trainer (Metal-accelerated) and saves a small adapter plus loss curves.
    On non-Apple-Silicon machines it cleanly reports that and skips.

Usage:
    python cli/finetune.py --kb papers
"""

import argparse
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.finetuning.train_mlx import run_mlx_finetuning


def main() -> None:
    """Parse args and launch MLX LoRA fine-tuning for the given KB."""
    parser = argparse.ArgumentParser(description="Fine-tune via MLX LoRA.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--kb", choices=["ophthalmology", "papers", "prior_auth"], default="ophthalmology"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir, train_losses, val_losses = run_mlx_finetuning(config, args.kb)

    if output_dir is None:
        print("Fine-tuning did not run (see message above).")
        return

    print("")
    print(f"Adapter + logs in {output_dir}")
    print(f"Captured {len(train_losses)} train-loss points and {len(val_losses)} val-loss points.")
    print("Explore the curves in notebooks/03_finetuning_process.ipynb")


if __name__ == "__main__":
    main()
