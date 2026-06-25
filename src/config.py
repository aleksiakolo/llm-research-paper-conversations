"""
src/config.py
=============
Central, typed configuration for the Research Paper Q&A system.

Why this exists:
    Every stage of the pipeline (scraping, indexing, fine-tuning, generation,
    evaluation) needs a handful of knobs. Rather than scatter constants across
    modules, we keep them in one place as plain dataclasses with sensible
    defaults and load optional overrides from a small YAML file.

Design choice: dataclasses + PyYAML, no Hydra and no metaclasses. The config is
something a reviewer should be able to read top-to-bottom in 60 seconds, so we
keep it deliberately boring: five sub-configs, flat fields, explicit defaults.
"""

import os
from dataclasses import dataclass, field

import yaml


@dataclass
class DataConfig:
    """Where source documents live and how they get chunked."""

    knowledge_base: str = "ophthalmology"  # "ophthalmology", "papers", or "prior_auth"
    arxiv_queries: list[str] = field(
        default_factory=lambda: [
            "deep learning diabetic retinopathy detection",
            "optical coherence tomography segmentation deep learning",
            "age-related macular degeneration retinal imaging classification",
            "anti-VEGF treatment response prediction OCT",
            "prior authorization natural language processing healthcare",
            "health insurance claims machine learning",
        ]
    )
    arxiv_max_papers: int = 30
    papers_dir: str = "data/papers"
    prior_auth_dir: str = "data/prior_auth"
    ophthalmology_dir: str = "data/ophthalmology"
    fhir_patients_dir: str = "data/fhir_patients"
    processed_dir: str = "data/processed"
    chunk_size: int = 500
    chunk_overlap: int = 100
    min_chunk_size: int = 100


@dataclass
class IndexConfig:
    """Embedding model and FAISS retrieval settings."""

    faiss_dir: str = "faiss_indexes"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_retrieval: int = 5


@dataclass
class FinetuneConfig:
    """LoRA fine-tuning hyper-parameters for MLX (Apple Silicon)."""

    base_model: str = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    output_dir: str = "models/finetuned_ophthalmology"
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
    """How we talk to the LLM (Ollama, OpenAI-compatible endpoint)."""

    ollama_base_url: str = "http://localhost:11434/v1"
    model_name: str = "llama3.2:3b"
    temperature: float = 0.1
    max_tokens: int = 512
    system_prompt: str = (
        "You are a knowledgeable ophthalmology assistant with expertise in retinal "
        "diseases, anti-VEGF treatments, prior authorization, and eyecare insurance.\n\n"
        "For ophthalmology/eyecare questions: use provided context AND your knowledge\n"
        "For general knowledge questions: answer directly from your knowledge\n"
        "For specific patient records or proprietary data: say you don't have access\n"
        "For highly specific questions outside your knowledge: say clearly you don't know\n\n"
        "Give complete helpful answers. Never truncate mid-explanation."
    )


@dataclass
class EvalConfig:
    """Evaluation data locations and metric settings."""

    eval_file: str = "data/eval/qa_pairs.json"
    retrieval_eval_file: str = "data/eval/retrieval_eval.json"
    results_dir: str = "results"
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    bertscore_model: str = "distilbert-base-uncased"


@dataclass
class Config:
    """Top-level container holding all five sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


# Maps a YAML top-level key to the attribute name on Config. Kept explicit so a
# typo in a YAML section is ignored loudly rather than silently swallowed.
_SECTIONS = ["data", "index", "finetune", "generation", "eval"]


def load_config(path: str = "config/base.yaml") -> Config:
    """Build a Config from defaults and apply any overrides found in `path`.

    Missing files are fine — we simply return the built-in defaults so the
    pipeline always has something usable.
    """
    config = Config()

    if not os.path.exists(path):
        print(f"[config] No YAML at '{path}'; using built-in defaults.")
        return config

    with open(path) as handle:
        raw = yaml.safe_load(handle) or {}

    # Manually update each sub-config with a flat setattr loop. No recursive
    # merge needed: the YAML mirrors the dataclass field names one-for-one.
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
