"""Tests for src/config.py: dataclass defaults and load_config override behavior."""

import textwrap

from src.config import Config, load_config


def test_config_builtin_defaults():
    """A bare Config() exposes the documented built-in defaults."""
    config = Config()

    assert config.data.chunk_size == 500
    assert config.data.chunk_overlap == 100
    assert config.data.min_chunk_size == 100

    assert config.index.top_k_retrieval == 5
    assert config.index.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"

    assert config.eval.k_values == [1, 3, 5, 10]

    assert config.finetune.base_model == "mlx-community/Llama-3.2-3B-Instruct-4bit"
    assert config.finetune.lora_rank == 8


def test_load_base_yaml_matches_defaults():
    """config/base.yaml mirrors the dataclass defaults one-for-one."""
    config = load_config("config/base.yaml")

    assert config.data.chunk_size == 500
    assert config.data.chunk_overlap == 100
    assert config.data.min_chunk_size == 100
    assert config.index.top_k_retrieval == 5
    assert config.index.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.eval.k_values == [1, 3, 5, 10]
    assert config.finetune.base_model == "mlx-community/Llama-3.2-3B-Instruct-4bit"
    assert config.finetune.lora_rank == 8
    assert config.generation.temperature == 0.1


def test_load_config_overrides_only_specified_fields(tmp_path):
    """An override YAML changes only its keys and leaves everything else default."""
    yaml_text = textwrap.dedent(
        """
        data:
          chunk_size: 250
        generation:
          temperature: 0.9
        """
    )
    override = tmp_path / "override.yaml"
    override.write_text(yaml_text)

    config = load_config(str(override))

    # Overridden values.
    assert config.data.chunk_size == 250
    assert config.generation.temperature == 0.9

    # Untouched fields in the same sections stay at their defaults.
    assert config.data.chunk_overlap == 100
    assert config.data.min_chunk_size == 100
    assert config.generation.max_tokens == 512

    # Other sections are entirely default.
    assert config.index.top_k_retrieval == 5
    assert config.eval.k_values == [1, 3, 5, 10]
    assert config.finetune.lora_rank == 8


def test_load_config_ignores_unknown_keys(tmp_path):
    """Unknown keys within a known section are ignored without raising."""
    yaml_text = textwrap.dedent(
        """
        data:
          chunk_size: 333
          totally_made_up_key: 42
        index:
          not_a_real_field: hello
        """
    )
    override = tmp_path / "unknown.yaml"
    override.write_text(yaml_text)

    config = load_config(str(override))

    # Known key applied, unknown keys silently dropped.
    assert config.data.chunk_size == 333
    assert not hasattr(config.data, "totally_made_up_key")
    assert not hasattr(config.index, "not_a_real_field")
    # Section with only unknown keys remains fully default.
    assert config.index.top_k_retrieval == 5


def test_load_config_missing_file_returns_defaults():
    """A nonexistent path yields the built-in defaults rather than an error."""
    config = load_config("does/not/exist.yaml")

    assert isinstance(config, Config)
    assert config.data.chunk_size == 500
    assert config.index.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.eval.k_values == [1, 3, 5, 10]
