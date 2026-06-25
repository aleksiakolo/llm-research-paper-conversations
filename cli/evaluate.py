"""
cli/evaluate.py
===============
Print the saved evaluation summary for one experiment.

Why it exists:
    run_experiment.py writes full metrics to results/<name>/evaluation.json. This
    script is the quick way to re-read those numbers as a clean table without
    re-running generation against the LLM.

Usage:
    python cli/evaluate.py --experiment rag_only
    python cli/evaluate.py --experiment combined
"""

import argparse
import json
import os
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.evaluation.evaluator import print_evaluation_summary


def main() -> None:
    """Parse args, load a results JSON, and print its summary table."""
    parser = argparse.ArgumentParser(description="Show an experiment's evaluation summary.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--experiment",
        choices=["rag_only", "finetune_only", "combined"],
        default="rag_only",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    results_path = os.path.join(config.eval.results_dir, args.experiment, "evaluation.json")

    if not os.path.exists(results_path):
        print(f"No results at {results_path}. Run the experiment first:")
        print(f"  python cli/run_experiment.py --mode {args.experiment} --kb papers")
        return

    with open(results_path) as handle:
        results = json.load(handle)

    print(f"Evaluation summary for '{args.experiment}' ({results.get('n', '?')} Q&A pairs):")
    print_evaluation_summary(results)


if __name__ == "__main__":
    main()
