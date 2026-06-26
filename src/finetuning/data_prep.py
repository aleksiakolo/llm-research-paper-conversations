"""Convert retrieved document chunks into MLX chat-format JSONL training data."""

import json
import os
import random

from src.indexing.chunker import TextChunk, load_chunks

# Below this a chunk is too short to split into anything useful.
_MIN_CHUNK_CHARS = 200


def chunks_to_training_data(chunks: list[TextChunk], system_prompt: str) -> list[dict]:
    examples: list[dict] = []

    for chunk in chunks:
        if len(chunk.text) < _MIN_CHUNK_CHARS:
            continue

        examples.append(_make_continuation_example(chunk, system_prompt))

        # A bare numeric "section" is a heading number, not a topic worth a Q&A.
        if _is_named_section(chunk.section):
            examples.append(_make_section_qa_example(chunk, system_prompt))

    print(f"[data_prep] Produced {len(examples)} training examples from {len(chunks)} chunks.")
    return examples


def _is_named_section(section: str) -> bool:
    if not section or not section.strip():
        return False
    return not section.strip().isdigit()


def _make_continuation_example(chunk: TextChunk, system_prompt: str) -> dict:
    split_at = int(len(chunk.text) * 0.70)
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Continue this research passage:\n\n" + chunk.text[:split_at],
            },
            {"role": "assistant", "content": chunk.text[split_at:]},
        ]
    }


def _make_section_qa_example(chunk: TextChunk, system_prompt: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"What is discussed in the {chunk.section}?"},
            {
                "role": "assistant",
                "content": f"In the {chunk.section}, the paper discusses: {chunk.text}",
            },
        ]
    }


def save_training_data(
    examples: list[dict],
    train_path: str,
    valid_path: str,
    split: float = 0.9,
) -> None:
    # Shuffle so an unshuffled split doesn't put whole papers entirely in one set.
    random.shuffle(examples)

    split_index = int(len(examples) * split)
    train_examples = examples[:split_index]
    valid_examples = examples[split_index:]

    _write_jsonl(train_examples, train_path)
    _write_jsonl(valid_examples, valid_path)

    print(f"[data_prep] Wrote {len(train_examples)} train examples -> {train_path}")
    print(f"[data_prep] Wrote {len(valid_examples)} valid examples -> {valid_path}")


def _write_jsonl(records: list[dict], path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(path, "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def build_from_chunks_file(chunks_path: str, system_prompt: str) -> list[dict]:
    print(f"[data_prep] Loading chunks from {chunks_path} ...")
    chunks = load_chunks(chunks_path)
    return chunks_to_training_data(chunks, system_prompt)
