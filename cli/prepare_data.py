"""
cli/prepare_data.py
===================
Turn indexed chunks into MLX chat-format JSONL for LoRA fine-tuning.

Why it exists:
    Fine-tuning needs supervised examples, not raw chunks. This script converts
    each chunk into "continuation" and "section Q&A" training examples and
    writes train.jsonl / valid.jsonl where mlx_lm.lora expects them.

Usage:
    python cli/prepare_data.py --kb papers
"""

import argparse
import os
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.finetuning.data_prep import chunks_to_training_data, save_training_data
from src.indexing.chunker import load_chunks


def main() -> None:
    """Parse args, build training examples from chunks, and save the JSONL splits."""
    parser = argparse.ArgumentParser(description="Build MLX fine-tuning data from chunks.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--kb", choices=["ophthalmology", "papers", "prior_auth"], default="ophthalmology"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    chunks_path = os.path.join(config.data.processed_dir, f"{args.kb}_chunks.json")

    if not os.path.exists(chunks_path):
        print(f"No chunks at {chunks_path}. Build the index first:")
        print(f"  python cli/build_index.py --kb {args.kb}")
        return

    chunks = load_chunks(chunks_path)
    examples = chunks_to_training_data(chunks, config.generation.system_prompt)
    if not examples:
        print("No training examples produced (chunks may be too short). Nothing to write.")
        return

    save_training_data(examples, config.finetune.train_file, config.finetune.valid_file)
    print("")
    print(f"Done. Next: python cli/finetune.py --kb {args.kb}")


if __name__ == "__main__":
    main()
