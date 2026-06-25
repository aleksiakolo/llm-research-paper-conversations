"""Tests for src/finetuning/train_mlx.py and src/finetuning/quantize.py.

All external effects are mocked: we never spawn a real training subprocess
and never hit a live Ollama server.
"""

import requests

from src.config import load_config
from src.finetuning import quantize, train_mlx


def _fail_if_called(*_args, **_kwargs):
    """A stand-in for subprocess.Popen that fails the test if invoked."""
    raise AssertionError("subprocess.Popen must not be called")


def test_run_mlx_finetuning_skips_on_non_apple_silicon(monkeypatch):
    """On a non-arm processor, training bails cleanly and never shells out."""
    monkeypatch.setattr(train_mlx.platform, "processor", lambda: "i386")
    monkeypatch.setattr(train_mlx.subprocess, "Popen", _fail_if_called)

    config = load_config()
    result = train_mlx.run_mlx_finetuning(config, "papers")

    assert result == (None, [], [])


def test_run_mlx_finetuning_missing_data_on_arm(monkeypatch, tmp_path):
    """On arm but with no train data present, it returns empty results gracefully."""
    monkeypatch.setattr(train_mlx.platform, "processor", lambda: "arm")
    monkeypatch.setattr(train_mlx.subprocess, "Popen", _fail_if_called)

    config = load_config()
    # Point the train_file at an empty tmp dir so _training_data_present is False.
    config.finetune.train_file = str(tmp_path / "train.jsonl")

    result = train_mlx.run_mlx_finetuning(config, "papers")

    assert result == (None, [], [])


def test_build_command_maps_lora_layers_and_required_flags():
    """_build_command maps lora_layers -> --num-layers and includes core flags."""
    config = load_config()
    config.finetune.lora_layers = 7
    config.finetune.num_iterations = 42

    command = train_mlx._build_command(config, "data/dir", "out/dir")

    # lora_layers is exposed via the mlx-lm 0.31 flag name --num-layers.
    assert "--num-layers" in command
    assert command[command.index("--num-layers") + 1] == "7"

    # Required flags must be present.
    assert "--iters" in command
    assert command[command.index("--iters") + 1] == "42"
    assert "--adapter-path" in command
    assert command[command.index("--adapter-path") + 1] == "out/dir"
    assert "--train" in command
    assert "--data" in command
    assert command[command.index("--data") + 1] == "data/dir"

    # The legacy flag name must NOT leak in.
    assert "--lora-layers" not in command


def test_build_command_entrypoint_is_mlx_lm_lora():
    """The command launches `python -m mlx_lm lora` (not the deprecated form)."""
    config = load_config()
    command = train_mlx._build_command(config, "data/dir", "out/dir")

    assert command[1:4] == ["-m", "mlx_lm", "lora"]
    assert command[0] == train_mlx.sys.executable


def test_distillation_note_is_substantial_string():
    """DISTILLATION_NOTE is a non-trivial design note string."""
    assert isinstance(quantize.DISTILLATION_NOTE, str)
    assert len(quantize.DISTILLATION_NOTE) > 50


class _FakeResponse:
    """Minimal stand-in for a requests.Response object."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_benchmark_quantization_returns_speed_metrics(monkeypatch):
    """With a mocked successful POST, the result reports model + tokens/sec."""

    def fake_post(*_args, **_kwargs):
        return _FakeResponse({"usage": {"completion_tokens": 20}})

    monkeypatch.setattr(quantize.requests, "post", fake_post)

    result = quantize.benchmark_quantization(
        "llama3.2:3b", ["What is RAG?"], "http://localhost:11434/v1"
    )

    assert result["model"] == "llama3.2:3b"
    assert "mean_tokens_per_sec" in result
    assert isinstance(result["mean_tokens_per_sec"], float)
    assert "mean_latency" in result


def test_benchmark_quantization_handles_connection_error(monkeypatch):
    """On a connection error, it returns a dict with a note instead of raising."""

    def raising_post(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("no server")

    monkeypatch.setattr(quantize.requests, "post", raising_post)

    result = quantize.benchmark_quantization(
        "llama3.2:3b", ["What is RAG?"], "http://localhost:11434/v1"
    )

    assert result["model"] == "llama3.2:3b"
    assert "note" in result
    # No speed metrics on a failed run.
    assert "mean_tokens_per_sec" not in result
