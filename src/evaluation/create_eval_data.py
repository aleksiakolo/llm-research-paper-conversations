"""Build the evaluation Q&A set used by the evaluator."""

import json
import os
import random
from typing import Any

from src.indexing.chunker import load_chunks

# Reference answers are kept short so surface-overlap metrics don't penalize a
# correct-but-long generation. These carry no relevant_chunk_ids: they grade the
# answer, not retrieval.
MANUAL_QA_PAIRS = [
    {
        "question": "What is retrieval augmented generation and why does it reduce hallucination?",
        "reference_answer": (
            "Retrieval augmented generation (RAG) retrieves relevant documents and "
            "feeds them to the language model as context before it answers. Grounding "
            "the response in retrieved evidence reduces hallucination because the model "
            "draws facts from the supplied passages instead of relying solely on its "
            "parametric memory."
        ),
        "category": "concept_rag",
    },
    {
        "question": "What is LoRA and how does it enable efficient fine-tuning?",
        "reference_answer": (
            "LoRA (Low-Rank Adaptation) freezes the pretrained weights and learns small "
            "low-rank update matrices injected into the model's layers. Because only "
            "these few parameters are trained, fine-tuning needs far less memory and "
            "compute while leaving the original model intact."
        ),
        "category": "concept_finetuning",
    },
    {
        "question": "What is MEDS and what clinical prediction tasks does it support?",
        "reference_answer": (
            "MEDS (Medical Event Data Standard) is a common schema for representing "
            "longitudinal patient event data so machine learning pipelines can share "
            "data and benchmarks. It supports clinical prediction tasks such as mortality, "
            "readmission, and length-of-stay prediction from electronic health records."
        ),
        "category": "concept_clinical",
    },
    {
        "question": "What is the difference between precision and recall in information retrieval?",
        "reference_answer": (
            "Precision is the fraction of retrieved items that are relevant, while recall "
            "is the fraction of all relevant items that were retrieved. Precision measures "
            "how clean the results are; recall measures how complete they are."
        ),
        "category": "concept_retrieval",
    },
    {
        "question": "What are the main evaluation metrics for text generation quality?",
        "reference_answer": (
            "Common text-generation metrics include BLEU and ROUGE for n-gram overlap "
            "with a reference, BERTScore for semantic similarity, and exact-match or "
            "token-F1 for short factual answers. They are typically reported together "
            "because no single metric captures quality on its own."
        ),
        "category": "concept_evaluation",
    },
    {
        "question": "How does fine-tuning differ from training a model from scratch?",
        "reference_answer": (
            "Fine-tuning starts from a pretrained model and adapts it to a new task or "
            "domain with a small amount of additional data, whereas training from scratch "
            "learns all weights from random initialization on a large corpus. Fine-tuning "
            "is far cheaper and needs much less data because it reuses learned representations."
        ),
        "category": "concept_finetuning",
    },
    {
        "question": "What is the purpose of chunk overlap in document indexing?",
        "reference_answer": (
            "Chunk overlap repeats some text at the boundary between adjacent chunks so "
            "context is not lost when a sentence or idea spans a split point. This keeps "
            "each chunk's embedding meaningful and improves retrieval for queries that fall "
            "near a boundary."
        ),
        "category": "concept_indexing",
    },
    {
        "question": "Why is AUC-ROC preferred over accuracy for imbalanced datasets?",
        "reference_answer": (
            "On imbalanced data, a model can score high accuracy by always predicting the "
            "majority class, which is uninformative. AUC-ROC instead measures how well the "
            "model ranks positives above negatives across all thresholds, so it is not "
            "fooled by class imbalance."
        ),
        "category": "concept_evaluation",
    },
]


def generate_eval_data(chunks_path, output_path, n_template=20):
    """Merge template Q&A built from real chunks with MANUAL_QA_PAIRS and save as JSON."""
    chunks = load_chunks(chunks_path)

    template_pairs = _build_template_pairs(chunks, n_template)
    if not template_pairs:
        print("[eval-data] No chunks available; saving manual pairs only.")

    # Copy so we never mutate the module-level constant.
    manual_pairs = []
    for pair in MANUAL_QA_PAIRS:
        record: dict[str, Any] = dict(pair)
        record["relevant_chunk_ids"] = []
        manual_pairs.append(record)

    all_pairs = template_pairs + manual_pairs
    _save_pairs(all_pairs, output_path)

    print(
        f"[eval-data] Wrote {len(all_pairs)} Q&A pairs "
        f"({len(template_pairs)} template + {len(manual_pairs)} manual) -> {output_path}"
    )
    return all_pairs


def _build_template_pairs(chunks, n_template):
    if not chunks:
        return []

    sample = random.sample(chunks, min(n_template, len(chunks)))
    pairs = []
    for chunk in sample:
        if chunk.section:
            question = f"What does the {chunk.section} section discuss?"
        else:
            question = f"What is discussed in {chunk.source}?"

        pairs.append(
            {
                "question": question,
                "reference_answer": chunk.text[:300],
                "category": "template",
                "relevant_chunk_ids": [chunk.chunk_id],
            }
        )
    return pairs


def _save_pairs(pairs, output_path):
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(pairs, handle, indent=2)
