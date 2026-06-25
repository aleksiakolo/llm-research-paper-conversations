"""
src/finetuning/data_prep.py
===========================
Convert retrieved document chunks into MLX chat-format JSONL training data.

Why this exists:
    mlx-lm's LoRA trainer expects a folder of `train.jsonl` / `valid.jsonl`
    files, where each line is a chat record: {"messages": [...]}. We do not have
    hand-written instruction/response pairs for these research papers, so we
    synthesize self-supervised tasks directly from the chunk text:

      - Continuation: feed the model the first 70% of a passage and teach it to
        produce the last 30%. This makes the small model fluent in the *style*
        and vocabulary of the corpus (citations, methods language, etc.).
      - Section Q&A: when a chunk carries a real named section (Methods,
        Results, ...), build a lightweight "what is discussed in the X?" pair so
        the model learns to ground answers in paper structure.

    Both tasks are weak supervision, but for domain adaptation of a 3B model on
    a modest corpus they are far cheaper than human labeling and good enough to
    shift the model toward the target distribution.
"""

import json
import os
import random

from src.indexing.chunker import TextChunk, load_chunks

# Below this many characters a chunk is too short to split 70/30 into anything
# useful, so we skip it entirely rather than emit a degenerate example.
_MIN_CHUNK_CHARS = 200


def chunks_to_training_data(chunks: list[TextChunk], system_prompt: str) -> list[dict]:
    """Build chat-format training examples (continuation + section Q&A) from chunks."""
    examples: list[dict] = []

    for chunk in chunks:
        # Skip chunks too small to yield a meaningful 70/30 continuation split.
        if len(chunk.text) < _MIN_CHUNK_CHARS:
            continue

        examples.append(_make_continuation_example(chunk, system_prompt))

        # Section Q&A only makes sense for a real, human-named section. A purely
        # numeric "section" (e.g. "3") is a heading number, not a topic, so it
        # would produce a nonsense "what is discussed in the 3?" prompt.
        if _is_named_section(chunk.section):
            examples.append(_make_section_qa_example(chunk, system_prompt))

    print(f"[data_prep] Produced {len(examples)} training examples from {len(chunks)} chunks.")
    return examples


def _is_named_section(section: str) -> bool:
    """Return True when section is a non-empty, non-numeric named heading."""
    if not section or not section.strip():
        return False
    # A bare number is a heading index, not a topic worth asking about.
    return not section.strip().isdigit()


_QUESTION_TEMPLATES = [
    "Explain {section} and its clinical significance.",
    "What should a clinician know about {section}?",
    "Describe the key aspects of {section}.",
    "Summarise {section} for a specialist audience.",
]

_CYCLE = 0


def _make_continuation_example(chunk: TextChunk, system_prompt: str) -> dict:
    """Completion example: first 60% of chunk → remaining 40%."""
    split_at = int(len(chunk.text) * 0.60)
    first_part = chunk.text[:split_at].rstrip()
    last_part = chunk.text[split_at:].lstrip()
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Complete the following clinical passage:\n\n" + first_part,
            },
            {"role": "assistant", "content": last_part},
        ]
    }


def _make_section_qa_example(chunk: TextChunk, system_prompt: str) -> dict:
    """Instruction Q&A: a clean question derived from the section name → full chunk text as the answer."""
    global _CYCLE
    template = _QUESTION_TEMPLATES[_CYCLE % len(_QUESTION_TEMPLATES)]
    _CYCLE += 1
    question = template.format(section=chunk.section)
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": chunk.text},
        ]
    }


def save_training_data(
    examples: list[dict],
    train_path: str,
    valid_path: str,
    split: float = 0.9,
) -> None:
    """Shuffle examples and write them as JSONL to train/valid paths by `split`."""
    # Shuffle so continuation and Q&A examples (and papers) interleave; an
    # unshuffled split would put whole papers entirely in train or valid.
    random.shuffle(examples)

    split_index = int(len(examples) * split)
    train_examples = examples[:split_index]
    valid_examples = examples[split_index:]

    _write_jsonl(train_examples, train_path)
    _write_jsonl(valid_examples, valid_path)

    print(f"[data_prep] Wrote {len(train_examples)} train examples -> {train_path}")
    print(f"[data_prep] Wrote {len(valid_examples)} valid examples -> {valid_path}")


def _write_jsonl(records: list[dict], path: str) -> None:
    """Write one json.dumps per line to `path`, creating parent dirs as needed."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def build_from_chunks_file(chunks_path: str, system_prompt: str) -> list[dict]:
    """Load chunks from a JSON file then convert them to training examples (CLI helper)."""
    print(f"[data_prep] Loading chunks from {chunks_path} ...")
    chunks = load_chunks(chunks_path)
    return chunks_to_training_data(chunks, system_prompt)
