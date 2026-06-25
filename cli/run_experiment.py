"""
cli/run_experiment.py
=====================
Run one or all three Q&A experiments and score them.

The three approaches under comparison:
    rag_only       FAISS retrieval + base Llama 3.2 3B (no fine-tuning)
    finetune_only  the model answering from parameters alone (no retrieval)
    combined       fine-tuned model + retrieval

Each experiment's config is read from config/<name>.yaml when present (so the
model tag / prompt can differ per approach), otherwise from --config. Results
land in results/<name>/evaluation.json; a roll-up is written to
results/comparison/summary.json when more than one experiment runs.

Usage:
    python cli/run_experiment.py --mode all --kb papers
    python cli/run_experiment.py --mode rag_only --kb papers
"""

import argparse
import json
import os
import sys

sys.path.insert(0, ".")

from src.config import load_config
from src.evaluation.create_eval_data import generate_eval_data
from src.evaluation.evaluator import run_full_evaluation
from src.generation.llm_client import OllamaClient


def load_experiment_config(name: str, fallback_path: str):
    """Return the config for an experiment, preferring config/<name>.yaml."""
    candidate = os.path.join("config", f"{name}.yaml")
    path = candidate if os.path.exists(candidate) else fallback_path
    return load_config(path)


def load_qa_pairs(config, kb: str) -> list:
    """Load the eval Q&A set, generating it from chunks if it doesn't exist yet."""
    eval_file = config.eval.eval_file
    if not os.path.exists(eval_file):
        print(f"[run_experiment] No eval set at {eval_file}; generating one...")
        chunks_path = os.path.join(config.data.processed_dir, f"{kb}_chunks.json")
        generate_eval_data(chunks_path, eval_file)

    with open(eval_file) as handle:
        return json.load(handle)


def run_rag_style(name: str, kb: str, fallback_config: str, qa_pairs: list):
    """Build a RetrievalQA chain and evaluate it (used by rag_only + combined)."""
    from src.rag.chain import build_rag_chain  # lazy: needs LangChain + an index

    config = load_experiment_config(name, fallback_config)
    try:
        chain = build_rag_chain(kb, config=config)
    except FileNotFoundError as error:
        print(f"[run_experiment] Skipping '{name}': {error}")
        return None
    return run_full_evaluation(config, name, qa_pairs, chain)


def run_finetune_only(kb: str, fallback_config: str, qa_pairs: list):
    """Evaluate the model answering with no retrieval (parameters only)."""
    config = load_experiment_config("finetune_only", fallback_config)
    client = OllamaClient(
        base_url=config.generation.ollama_base_url,
        model=config.generation.model_name,
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
    )

    def answer_fn(question: str):
        # No context chunks: this isolates what the (fine-tuned) model knows.
        answer, elapsed, _tokens = client.generate(
            question, system_prompt=config.generation.system_prompt
        )
        return answer, elapsed, []

    return run_full_evaluation(config, "finetune_only", qa_pairs, answer_fn)


def write_comparison(results: dict, results_dir: str) -> None:
    """Write a compact roll-up of the key metrics across experiments."""
    summary = {}
    for name, res in results.items():
        gen = res.get("generation", {})
        rag = res.get("rag") or {}
        eff = res.get("efficiency", {})
        summary[name] = {
            "bleu1": gen.get("bleu1"),
            "rouge1_f": gen.get("rouge1_f"),
            "bertscore_f1": gen.get("bertscore_f1"),
            "token_f1": gen.get("token_f1"),
            "faithfulness": rag.get("faithfulness"),
            "grounding_rate": rag.get("grounding_rate"),
            "mean_latency_s": eff.get("mean_latency_s"),
        }

    out_dir = os.path.join(results_dir, "comparison")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[run_experiment] Comparison summary written to {out_path}")


def main() -> None:
    """Parse args, run the requested experiment(s), and roll up the results."""
    parser = argparse.ArgumentParser(description="Run RAG / fine-tune / combined experiments.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--mode",
        choices=["all", "rag_only", "finetune_only", "combined"],
        default="all",
    )
    parser.add_argument("--kb", choices=["papers", "prior_auth"], default="papers")
    args = parser.parse_args()

    base_config = load_config(args.config)
    qa_pairs = load_qa_pairs(base_config, args.kb)
    print(f"[run_experiment] Loaded {len(qa_pairs)} Q&A pairs.")

    modes = ["rag_only", "finetune_only", "combined"] if args.mode == "all" else [args.mode]
    results = {}
    for mode in modes:
        print("")
        print(f"===== Experiment: {mode} =====")
        if mode == "rag_only":
            res = run_rag_style("rag_only", args.kb, args.config, qa_pairs)
        elif mode == "combined":
            res = run_rag_style("combined", args.kb, args.config, qa_pairs)
        else:
            res = run_finetune_only(args.kb, args.config, qa_pairs)
        if res is not None:
            results[mode] = res

    if len(results) >= 2:
        write_comparison(results, base_config.eval.results_dir)

    print("")
    print(f"Finished. Ran {len(results)} experiment(s). See results/ and notebook 06.")


if __name__ == "__main__":
    main()
