"""Tests for src.generation.llm_client.OllamaClient.

All network access is mocked: requests.get (the /api/tags health check at init)
and requests.post (the /v1/chat/completions chat call) are patched so no real
Ollama server is contacted.
"""

from src.generation.llm_client import OllamaClient


class _FakeResponse:
    """Minimal stand-in for a requests.Response."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _patch_get(monkeypatch, model="llama3.2:3b"):
    """Patch requests.get so the health check sees `model` as available."""
    payload = {"models": [{"name": model}]}

    def fake_get(url, *args, **kwargs):
        return _FakeResponse(payload)

    monkeypatch.setattr("src.generation.llm_client.requests.get", fake_get)


def _patch_post(monkeypatch, captured, content="hello", completion_tokens=7):
    """Patch requests.post to record the call and return an OpenAI-shaped dict."""
    payload = {
        "choices": [{"message": {"content": content}}],
        "usage": {"completion_tokens": completion_tokens},
    }

    def fake_post(url, *args, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _FakeResponse(payload)

    monkeypatch.setattr("src.generation.llm_client.requests.post", fake_post)


def test_constructs_without_error(monkeypatch):
    _patch_get(monkeypatch)
    client = OllamaClient()
    assert client.base_url == "http://localhost:11434/v1"
    assert client.model == "llama3.2:3b"


def test_generate_returns_three_tuple(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    result = client.generate("hi")

    assert isinstance(result, tuple)
    assert len(result) == 3
    answer, elapsed, tokens = result
    assert answer == "hello"
    assert isinstance(elapsed, float)
    assert elapsed >= 0
    assert tokens == 7


def test_generate_posts_to_chat_completions_endpoint(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    client.generate("hi")

    assert captured["url"] == "http://localhost:11434/v1/chat/completions"


def test_generate_omits_empty_system_prompt(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    client.generate("hi")

    messages = captured["json"]["messages"]
    roles = [m["role"] for m in messages]
    assert roles == ["user"]
    assert messages[0]["content"] == "hi"


def test_generate_includes_system_prompt_when_given(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    client.generate("hi", system_prompt="be terse")

    messages = captured["json"]["messages"]
    assert messages[0] == {"role": "system", "content": "be terse"}
    assert messages[1] == {"role": "user", "content": "hi"}


def test_generate_with_context_numbers_chunks(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    answer, elapsed, tokens = client.generate_with_context("q", ["ctxA", "ctxB"])

    assert answer == "hello"
    assert tokens == 7

    sent_messages = captured["json"]["messages"]
    user_prompt = sent_messages[-1]["content"]
    assert "[1] ctxA" in user_prompt
    assert "[2] ctxB" in user_prompt
    assert "Question: q" in user_prompt


def test_generate_with_context_uses_rag_system_prompt(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient()
    client.generate_with_context("q", ["only chunk"])

    sent_messages = captured["json"]["messages"]
    assert sent_messages[0]["role"] == "system"
    assert "research assistant" in sent_messages[0]["content"]


def test_missing_usage_defaults_token_count_to_zero(monkeypatch):
    _patch_get(monkeypatch)

    def fake_post(url, *args, **kwargs):
        return _FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("src.generation.llm_client.requests.post", fake_post)

    client = OllamaClient()
    answer, _elapsed, tokens = client.generate("hi")
    assert answer == "ok"
    assert tokens == 0


def test_payload_carries_model_and_settings(monkeypatch):
    _patch_get(monkeypatch)
    captured = {}
    _patch_post(monkeypatch, captured)

    client = OllamaClient(temperature=0.3, max_tokens=128)
    client.generate("hi")

    body = captured["json"]
    assert body["model"] == "llama3.2:3b"
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 128
