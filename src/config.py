"""Typed configuration for the research-paper RAG + fine-tuning pipeline.

Plain dataclasses with defaults; load_config() applies overrides from a YAML file.
"""

import os
from dataclasses import dataclass, field

import yaml


@dataclass
class DataConfig:
    knowledge_base: str = "papers"
    arxiv_queries: list[str] = field(
        default_factory=lambda: [
            "retrieval augmented generation language models",
            "low-rank adaptation LoRA fine-tuning",
            "parameter efficient fine-tuning large language models",
            "instruction tuning large language models",
            "dense passage retrieval",
            "evaluating large language models",
        ]
    )
    arxiv_max_papers: int = 30
    papers_dir: str = "data/papers"
    processed_dir: str = "data/processed"
    chunk_size: int = 500
    chunk_overlap: int = 100
    min_chunk_size: int = 100


@dataclass
class IndexConfig:
    faiss_dir: str = "faiss_indexes"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_retrieval: int = 5


@dataclass
class FinetuneConfig:
    """LoRA fine-tuning hyper-parameters for MLX (Apple Silicon)."""

    base_model: str = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    output_dir: str = "models/finetuned_papers"
    train_file: str = "data/train/train.jsonl"
    valid_file: str = "data/train/valid.jsonl"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_layers: int = 8
    num_iterations: int = 1000
    batch_size: int = 4
    learning_rate: float = 1e-4
    save_every: int = 100
    max_seq_length: int = 512


@dataclass
class GenerationConfig:
    ollama_base_url: str = "http://localhost:11434/v1"
    model_name: str = "llama3.2:3b"
    temperature: float = 0.1
    max_tokens: int = 512
    system_prompt: str = (
        "You are a research assistant that answers questions about machine learning "
        "papers. When retrieved context is provided, ground your answer in it and be "
        "specific about methods and results. If the context does not cover the "
        "question, answer from your own knowledge and say so. Be concise and accurate."
    )


@dataclass
class EvalConfig:
    eval_file: str = "data/eval/qa_pairs.json"
    retrieval_eval_file: str = "data/eval/retrieval_eval.json"
    results_dir: str = "results"
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    bertscore_model: str = "distilbert-base-uncased"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


_SECTIONS = ["data", "index", "finetune", "generation", "eval"]


def load_config(path: str = "config/base.yaml") -> Config:
    """Build a Config from defaults and apply any overrides found in `path`."""
    config = Config()

    if not os.path.exists(path):
        print(f"[config] No YAML at '{path}'; using built-in defaults.")
        return config

    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}

    for section in _SECTIONS:
        values = raw.get(section)
        if not isinstance(values, dict):
            continue
        sub_config = getattr(config, section)
        for key, value in values.items():
            if hasattr(sub_config, key):
                setattr(sub_config, key, value)
            else:
                print(f"[config] Ignoring unknown key '{section}.{key}'")

    print(f"[config] Loaded overrides from '{path}'.")
    return config
