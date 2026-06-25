"""Tests for src/finetuning/data_prep.py (no network, pure-text synthesis)."""

import json

from src.finetuning.data_prep import chunks_to_training_data, save_training_data
from src.indexing.chunker import TextChunk

SYSTEM_PROMPT = "You are a helpful research assistant."

# A passage comfortably over the 200-char minimum so the 70/30 split is non-trivial.
LONG_TEXT = (
    "Retrieval augmented generation grounds language model outputs in retrieved "
    "source passages rather than relying solely on parametric memory, which "
    "measurably reduces hallucination on knowledge intensive question answering "
    "benchmarks across multiple domains and corpora studied in this work."
)


def _long_chunk(section):
    """A TextChunk with text > 200 chars in the given section."""
    return TextChunk("paperX__sec__0", "paperX", LONG_TEXT, section, 0)


def test_long_text_is_over_minimum():
    """Guard: the shared fixture text must exceed the 200-char skip threshold."""
    assert len(LONG_TEXT) > 200


def test_short_chunk_yields_no_examples():
    """A chunk under 200 chars is skipped entirely (no continuation, no Q&A)."""
    short = TextChunk("paperX__Methods__0", "paperX", "Too short.", "Methods", 0)
    assert len(short.text) < 200
    assert chunks_to_training_data([short], SYSTEM_PROMPT) == []


def test_named_section_yields_continuation_and_section_qa():
    """A long chunk in a named section yields exactly two examples."""
    examples = chunks_to_training_data([_long_chunk("Methods")], SYSTEM_PROMPT)
    assert len(examples) == 2

    user_contents = [ex["messages"][1]["content"] for ex in examples]
    assert any("Continue this research passage" in c for c in user_contents)
    assert any("What is discussed in the" in c for c in user_contents)


def test_continuation_split_is_70_30_by_characters():
    """Continuation user content holds the first 70%; assistant holds the rest."""
    examples = chunks_to_training_data([_long_chunk("Methods")], SYSTEM_PROMPT)
    cont = next(
        ex for ex in examples if "Continue this research passage" in ex["messages"][1]["content"]
    )
    split_at = int(len(LONG_TEXT) * 0.70)
    user = cont["messages"][1]["content"]
    assistant = cont["messages"][2]["content"]
    assert user == "Continue this research passage:\n\n" + LONG_TEXT[:split_at]
    assert assistant == LONG_TEXT[split_at:]


def test_section_qa_references_section_name():
    """Section Q&A prompt and answer both name the section."""
    examples = chunks_to_training_data([_long_chunk("Results")], SYSTEM_PROMPT)
    qa = next(ex for ex in examples if "What is discussed in the" in ex["messages"][1]["content"])
    assert qa["messages"][1]["content"].startswith("What is discussed in the Results?")
    assert qa["messages"][2]["content"].startswith("In the Results, the paper discusses:")


def test_message_roles_are_system_user_assistant_in_order():
    """Every emitted example has roles system/user/assistant in that exact order."""
    examples = chunks_to_training_data([_long_chunk("Methods")], SYSTEM_PROMPT)
    assert examples
    for ex in examples:
        roles = [m["role"] for m in ex["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert ex["messages"][0]["content"] == SYSTEM_PROMPT


def test_numeric_section_yields_continuation_but_not_section_qa():
    """A purely numeric section is a heading index, so it gets no Q&A example."""
    examples = chunks_to_training_data([_long_chunk("3")], SYSTEM_PROMPT)
    assert len(examples) == 1
    assert "Continue this research passage" in examples[0]["messages"][1]["content"]
    user_contents = [ex["messages"][1]["content"] for ex in examples]
    assert not any("What is discussed in the" in c for c in user_contents)


def test_empty_section_yields_continuation_but_not_section_qa():
    """A blank/whitespace section is unnamed: continuation only, no Q&A example."""
    examples = chunks_to_training_data([_long_chunk("   ")], SYSTEM_PROMPT)
    assert len(examples) == 1
    assert "Continue this research passage" in examples[0]["messages"][1]["content"]
    user_contents = [ex["messages"][1]["content"] for ex in examples]
    assert not any("What is discussed in the" in c for c in user_contents)


def test_save_training_data_writes_both_files_with_90_10_split(tmp_path):
    """save_training_data writes both files split ~90/10, every line valid JSON."""
    examples = [{"messages": [{"role": "user", "content": f"ex {i}"}]} for i in range(100)]
    train_path = tmp_path / "train.jsonl"
    valid_path = tmp_path / "valid.jsonl"

    save_training_data(examples, str(train_path), str(valid_path), split=0.9)

    assert train_path.exists()
    assert valid_path.exists()

    train_lines = train_path.read_text().splitlines()
    valid_lines = valid_path.read_text().splitlines()

    # int(100 * 0.9) == 90 train, remainder 10 valid.
    assert len(train_lines) == 90
    assert len(valid_lines) == 10
    assert len(train_lines) + len(valid_lines) == len(examples)

    for line in train_lines + valid_lines:
        record = json.loads(line)
        assert "messages" in record
