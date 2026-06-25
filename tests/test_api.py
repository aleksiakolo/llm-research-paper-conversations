"""
tests/test_api.py
=================
Hermetic FastAPI tests for src/api/app.py (the Visentia ophthalmology demo).

Everything external is mocked before the TestClient is constructed:
    - OllamaClient is replaced with an in-process fake whose constructor does no
      network I/O and whose generate() returns a canned (answer, latency, tokens).
    - app._get_store is patched per-test so no real FAISS index / SentenceTransformer
      is ever loaded (fast + deterministic): either None (no index) or a fake store.
    - requests.get (used by /health to probe Ollama) is patched to fail fast.

The /patients, /generate-prior-auth, and /generate-pdf paths run fully offline:
the FHIR bundles in data/fhir_patients/ are committed fixtures, the criteria logic
is deterministic, the letter falls back to a template when the LLM "errors", and
the PDF is rendered locally by reportlab.

The startup hook fires when the TestClient context manager is entered, so all
patches are installed *before* `with TestClient(app)` runs.
"""

import requests
from fastapi.testclient import TestClient

import src.api.app as app_module

CANNED_ANSWER = "Canned model answer."
CANNED_LATENCY = 0.123
CANNED_TOKENS = 7


class _FakeOllamaClient:
    """Stand-in for OllamaClient: no network, deterministic generate()."""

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
    """Minimal TextChunk stand-in for retrieval results."""

    def __init__(self, text, source="ophthalmology_knowledge", section="AMD"):
        self.text = text
        self.source = source
        self.section = section


class _FakeStore:
    """Stand-in native FaissStore returning one strongly-relevant chunk."""

    def __init__(self):
        self.chunks = [_FakeChunk("Wet AMD is treated with anti-VEGF injections.")]

    def search(self, query, k):
        # Score 0.7 is above app.RELEVANCE_THRESHOLD, so context is used.
        return [(self.chunks[0], 0.7)]


def _raise_request_exception(*args, **kwargs):
    """requests.get replacement: simulate Ollama being unreachable."""
    raise requests.exceptions.RequestException("offline in tests")


def _make_client(monkeypatch, store=None):
    """Install hermetic patches and return an entered TestClient.

    `store` controls what _get_store returns for every KB: None (no index) or a
    fake store. Resets module state + sessions so startup wires fakes cleanly.
    """
    monkeypatch.setattr(app_module, "OllamaClient", _FakeOllamaClient)
    monkeypatch.setattr(app_module, "_get_store", lambda kb: store)
    # Never load the real MLX fine-tuned model in tests: force the base-model path.
    monkeypatch.setattr(app_module, "_get_finetuned_client", lambda: None)
    monkeypatch.setattr(app_module.requests, "get", _raise_request_exception)

    monkeypatch.setitem(app_module.state, "config", None)
    monkeypatch.setitem(app_module.state, "client", None)
    monkeypatch.setitem(app_module.state, "mlx_client", None)
    monkeypatch.setitem(app_module.state, "mlx_unavailable", False)
    monkeypatch.setitem(app_module.state, "stores", {})
    monkeypatch.setitem(app_module.state, "errors", {})
    monkeypatch.setitem(app_module.state, "patients", None)
    app_module.conversation_sessions.clear()

    client = TestClient(app_module.app)
    client.__enter__()
    return client


# --------------------------------------------------------------------------- #
# Metadata endpoints
# --------------------------------------------------------------------------- #
def test_modes_returns_three_modes(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        data = client.get("/modes").json()
        assert [m["id"] for m in data] == ["rag", "finetune", "combined"]
    finally:
        client.__exit__(None, None, None)


def test_health_offline(monkeypatch):
    client = _make_client(monkeypatch)  # store=None -> no index loaded
    try:
        data = client.get("/health").json()
        assert {"status", "ollama", "index_loaded", "knowledge_base"}.issubset(data.keys())
        assert data["status"] == "ok"
        assert data["ollama"] is False  # requests.get patched to fail
        assert data["index_loaded"] is False  # no store loaded
        assert data["knowledge_base"] == "ophthalmology"
    finally:
        client.__exit__(None, None, None)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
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
        assert "crypto.randomUUID" in body  # per-session id
        assert "Ophthalmology" in body
    finally:
        client.__exit__(None, None, None)


def test_prior_auth_page_served(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.get("/prior-auth")
        assert resp.status_code == 200
        body = resp.text
        assert "/generate-pdf" in body
        assert "/patients" in body
    finally:
        client.__exit__(None, None, None)


# --------------------------------------------------------------------------- #
# /chat
# --------------------------------------------------------------------------- #
def test_chat_finetune_mode_no_retrieval(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.post("/chat", json={"question": "What is AMD?", "mode": "finetune"})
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
    client = _make_client(monkeypatch)  # store=None
    try:
        resp = client.post("/chat", json={"question": "What is wet AMD?", "mode": "rag"})
        assert resp.status_code == 503
        assert "build_index.py" in resp.json()["detail"]
    finally:
        client.__exit__(None, None, None)


def test_chat_rag_with_index_returns_chunks(monkeypatch):
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        resp = client.post("/chat", json={"question": "What is wet AMD?", "mode": "rag"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["answer"] == CANNED_ANSWER
        assert len(data["retrieved_chunks"]) == 1
        assert data["retrieved_chunks"][0]["score"] == 0.7
        assert data["sources"] == ["ophthalmology_knowledge"]
    finally:
        client.__exit__(None, None, None)


def test_chat_combined_mode_retrieves_and_falls_back(monkeypatch):
    """Combined mode retrieves context; with no adapter it falls back to the base model."""
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        resp = client.post("/chat", json={"question": "Treat wet AMD?", "mode": "combined"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "combined"
        assert len(data["retrieved_chunks"]) == 1  # retrieval ran
        assert data["answer"] == CANNED_ANSWER  # _get_finetuned_client patched -> base model
    finally:
        client.__exit__(None, None, None)


def test_chat_memory_persists_per_session(monkeypatch):
    """PROBLEM-1: history is stored server-side keyed by session_id."""
    client = _make_client(monkeypatch, store=_FakeStore())
    try:
        client.post(
            "/chat", json={"question": "What is wet AMD?", "mode": "rag", "session_id": "s1"}
        )
        assert "s1" in app_module.conversation_sessions
        mem = app_module.conversation_sessions["s1"]
        messages = mem.load_memory_variables({})["history"]
        # One turn -> a human message and an AI message are retained.
        assert len(messages) == 2
        assert any("wet AMD" in m.content for m in messages)
    finally:
        client.__exit__(None, None, None)


# --------------------------------------------------------------------------- #
# Prior authorization
# --------------------------------------------------------------------------- #
def test_patients_returns_five(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        data = client.get("/patients").json()
        assert isinstance(data, list)
        assert len(data) == 5
        required = {"patient_id", "name", "payer", "requested_drug", "icd_code", "fhir_reference"}
        assert required.issubset(data[0].keys())
    finally:
        client.__exit__(None, None, None)


def test_generate_prior_auth_offline_fallback(monkeypatch):
    """With the LLM 'erroring', the letter falls back to a deterministic template."""
    error_client = _FakeOllamaClient()
    error_client.generate = lambda prompt, system_prompt="": ("<error: offline>", 0.0, 0)
    client = _make_client(monkeypatch)
    monkeypatch.setitem(app_module.state, "client", error_client)
    try:
        resp = client.post(
            "/generate-prior-auth",
            json={"patient_id": "patient-001", "injection_date": "2026-07-20", "mode": "combined"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["fhir_reference"] == "patient-001"
        assert data["letter"]  # non-empty fallback letter
        assert len(data["criteria_checklist"]) >= 3
        assert data["approval_likelihood"] in {
            "likely_approved",
            "review_required",
            "likely_denied",
        }
    finally:
        client.__exit__(None, None, None)


def test_generate_prior_auth_unknown_patient_404(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.post(
            "/generate-prior-auth",
            json={"patient_id": "nope", "injection_date": "2026-07-20", "mode": "combined"},
        )
        assert resp.status_code == 404
    finally:
        client.__exit__(None, None, None)


def test_davis_medicare_step_therapy_flagged(monkeypatch):
    """Verification step 10: Eleanor Davis (Medicare) raises a step-therapy review flag."""
    client = _make_client(monkeypatch)
    try:
        resp = client.post(
            "/generate-prior-auth",
            json={"patient_id": "patient-003", "injection_date": "2026-07-20", "mode": "combined"},
        )
        data = resp.json()
        assert data["approval_likelihood"] == "review_required"
        assert data["approval_color"] == "amber"
        step_rows = [
            c for c in data["criteria_checklist"] if "step therapy" in c["criterion"].lower()
        ]
        assert step_rows and step_rows[0]["met"] is None  # amber review, not green/red
    finally:
        client.__exit__(None, None, None)


def test_generate_pdf_returns_pdf_bytes(monkeypatch):
    client = _make_client(monkeypatch)
    try:
        resp = client.post(
            "/generate-pdf",
            json={
                "patient_id": "patient-001",
                "injection_date": "2026-07-20",
                "letter_content": "This is the reviewed clinical justification.\n\nSecond paragraph.",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert "attachment" in resp.headers.get("content-disposition", "")
        assert resp.content[:5] == b"%PDF-"
    finally:
        client.__exit__(None, None, None)
