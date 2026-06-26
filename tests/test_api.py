"""Hermetic tests for the chat API (src/api/app.py).

Everything external is mocked before the TestClient starts: OllamaClient is a
no-network fake, _get_store returns None or a fake store (no real FAISS load),
_get_finetuned_client is forced off, and requests.get (the /health probe) fails
fast. The startup hook runs when the TestClient context is entered, so patches
must be installed first.
"""

import requests
from fastapi.testclient import TestClient

import src.api.app as app_module

CANNED_ANSWER = "Canned model answer."
CANNED_LATENCY = 0.123
CANNED_TOKENS = 7


class _FakeOllamaClient:
    def __init__(
        self,
        base_url="http://localhost:11434/v1",
        model="llama3.2:3b",
        temperature=0.1,
        max_tokens=512,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt, system_prompt=""):
        return CANNED_ANSWER, CANNED_LATENCY, CANNED_TOKENS


class _FakeChunk:
    def __init__(self, text, source="lora_paper", section="Method"):
        self.text = text
        self.source = source
        self.section = section


class _FakeStore:
    def __init__(self):
        self.chunks = [_FakeChunk("LoRA freezes the base weights and trains low-rank adapters.")]

    def search(self, query, k):
        return [(self.chunks[0], 0.7)]  # 0.7 > RELEVANCE_THRESHOLD, so context is used


def _raise_request_exception(*args, **kwargs):
    raise requests.exceptions.RequestException("offline in tests")


def _make_client(monkeypatch, store=None):
    monkeypatch.setattr(app_module, "OllamaClient", _FakeOllamaClient)
    monkeypatch.setattr(app_module, "_get_store", lambda kb: store)
    monkeypatch.setattr(app_module, "_get_finetuned_client", lambda: None)
    monkeypatch.setattr(app_module.requests, "get", _raise_request_exception)

    monkeypatch.setitem(app_module.state, "config", None)
    monkeypatch.setitem(app_module.state, "client", None)
    monkeypatch.setitem(app_module.state, "mlx_client", None)
    monkeypatch.setitem(app_module.state, "mlx_unavailable", False)
    monkeypatch.setitem(app_module.state, "stores", {})
    monkeypatch.setitem(app_module.state, "errors", {})
    app_module.conversation_sessions.clear()

    client = TestClient(app_module.app)
    client.__enter__()
    return client


def test_modes_returns_three_modes(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        data = client.get("/modes").json()
        assert [m["id"] for m in data] == ["rag", "finetune", "combined"]
    finally:
        client.__exit__(None, None, None)


def test_health_offline(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        data = client.get("/health").json()
        assert {"status", "ollama", "index_loaded", "knowledge_base"}.issubset(data.keys())
        assert data["status"] == "ok"
        assert data["ollama"] is False
        assert data["index_loaded"] is False
        assert data["knowledge_base"] == "papers"
    finally:
        client.__exit__(None, None, None)


def test_root_redirects_to_chatbot(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code in (307, 308)
        assert resp.headers["location"] == "/chatbot"
    finally:
        client.__exit__(None, None, None)


def test_chatbot_page_served(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.get("/chatbot")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        body = resp.text
        assert "crypto.randomUUID" in body
        assert "Research Paper Q&A" in body
    finally:
        client.__exit__(None, None, None)


def test_chat_finetune_mode_no_retrieval(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.post("/chat", json={"question": "What is LoRA?", "mode": "finetune"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == CANNED_ANSWER
        assert data["mode"] == "finetune"
        assert data["retrieved_chunks"] == []
        assert data["sources"] == []
        assert data["latency_seconds"] == round(CANNED_LATENCY, 3)
    finally:
        client.__exit__(None, None, None)


def test_chat_rag_no_index_returns_503(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.post("/chat", json={"question": "What is LoRA?", "mode": "rag"})
        assert resp.status_code == 503
        assert "build_index.py" in resp.json()["detail"]
    finally:
        client.__exit__(None, None, None)


def test_chat_rag_with_index_returns_chunks(monkeypatch):
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        resp = client.post("/chat", json={"question": "What is LoRA?", "mode": "rag"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == CANNED_ANSWER
        assert len(data["retrieved_chunks"]) == 1
        assert data["retrieved_chunks"][0]["score"] == 0.7
        assert data["sources"] == ["lora_paper"]
    finally:
        client.__exit__(None, None, None)


def test_chat_combined_mode_retrieves_and_falls_back(monkeypatch):
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        resp = client.post("/chat", json={"question": "How does LoRA train?", "mode": "combined"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "combined"
        assert len(data["retrieved_chunks"]) == 1
        assert data["answer"] == CANNED_ANSWER  # no adapter -> base model fallback
    finally:
        client.__exit__(None, None, None)


def test_chat_memory_persists_per_session(monkeypatch):
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        client.post("/chat", json={"question": "What is LoRA?", "mode": "rag", "session_id": "s1"})
        assert "s1" in app_module.conversation_sessions
        mem = app_module.conversation_sessions["s1"]
        messages = mem.load_memory_variables({})["history"]
        assert len(messages) == 2
        assert any("LoRA" in m.content for m in messages)
    finally:
        client.__exit__(None, None, None)
