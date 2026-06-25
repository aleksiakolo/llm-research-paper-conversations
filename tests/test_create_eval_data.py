"""Tests for src/evaluation/create_eval_data.py."""

import json

from src.evaluation.create_eval_data import MANUAL_QA_PAIRS, generate_eval_data
from src.indexing.chunker import save_chunks


def test_manual_qa_pairs_well_formed():
    assert isinstance(MANUAL_QA_PAIRS, list)
    assert len(MANUAL_QA_PAIRS) >= 8
    for pair in MANUAL_QA_PAIRS:
        for key in ("question", "reference_answer", "category"):
            assert key in pair
            assert isinstance(pair[key], str)
            assert pair[key].strip()


def test_generate_eval_data_merges_template_and_manual(tmp_path, sample_chunks):
    chunks_path = tmp_path / "chunks.json"
    output_path = tmp_path / "eval.json"
    save_chunks(sample_chunks, str(chunks_path))

    result = generate_eval_data(str(chunks_path), str(output_path), n_template=5)

    # 3 chunks -> at most 5 template pairs, so exactly 3 here.
    n_template = min(5, len(sample_chunks))
    expected_len = n_template + len(MANUAL_QA_PAIRS)

    assert isinstance(result, list)
    assert len(result) == expected_len

    with open(output_path) as handle:
        saved = json.load(handle)
    assert saved == result
    assert len(saved) == expected_len

    # All manual questions are present in the output.
    saved_questions = {item["question"] for item in saved}
    for pair in MANUAL_QA_PAIRS:
        assert pair["question"] in saved_questions

    # Manual pairs carry an empty relevant set; template pairs carry chunk ids.
    manual_questions = {p["question"] for p in MANUAL_QA_PAIRS}
    chunk_ids = {c.chunk_id for c in sample_chunks}
    for item in saved:
        assert "relevant_chunk_ids" in item
        if item["question"] in manual_questions:
            assert item["relevant_chunk_ids"] == []
        else:
            assert item["category"] == "template"
            assert len(item["relevant_chunk_ids"]) == 1
            assert item["relevant_chunk_ids"][0] in chunk_ids


def test_generate_eval_data_caps_template_at_n_template(tmp_path, sample_chunks):
    chunks_path = tmp_path / "chunks.json"
    output_path = tmp_path / "eval.json"
    save_chunks(sample_chunks, str(chunks_path))

    result = generate_eval_data(str(chunks_path), str(output_path), n_template=2)

    template = [item for item in result if item["category"] == "template"]
    assert len(template) == 2
    assert len(result) == 2 + len(MANUAL_QA_PAIRS)


def test_generate_eval_data_missing_chunks_falls_back(tmp_path):
    chunks_path = tmp_path / "does_not_exist.json"
    output_path = tmp_path / "eval.json"

    # No raise even though the chunks file is absent.
    result = generate_eval_data(str(chunks_path), str(output_path), n_template=5)

    assert output_path.exists()
    with open(output_path) as handle:
        saved = json.load(handle)

    assert saved == result
    # Only the manual pairs are written; no template pairs.
    assert len(saved) == len(MANUAL_QA_PAIRS)
    assert all(item["category"] != "template" for item in saved)

    saved_questions = {item["question"] for item in saved}
    for pair in MANUAL_QA_PAIRS:
        assert pair["question"] in saved_questions
        # Original constant is never mutated with relevant_chunk_ids.
        assert "relevant_chunk_ids" not in pair
