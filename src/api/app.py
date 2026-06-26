"""
src/api/app.py
==============
A single FastAPI backend serving two demo surfaces for the Visentia
ophthalmology platform:

  * /chatbot     — a conversational ophthalmology assistant (RAG / Fine-tuned /
                   Combined) with server-side session memory so follow-up
                   questions work.
  * /prior-auth  — a two-step prior-authorization generator that reads FHIR
                   patient records, drafts a payer-specific letter, scores the
                   coverage criteria, and exports a clinical PDF.

Why this exists:
    The notebooks and CLI exercise the pipeline programmatically, but a clinician
    (or a physician-founder) wants to *try* it. This module is that demo surface.

Design notes:
    - The app MUST start even when no FAISS index has been built yet. Config and
      the Ollama client load at startup; the native FAISS store is loaded lazily
      per knowledge base and any failure is captured (not raised) so the server
      stays up and tells the user exactly how to fix it.
    - OMP_NUM_THREADS is pinned to 1 BEFORE faiss/torch import. The API only ever
      holds one faiss context (the native store) and only encodes single queries,
      so it never hits the faiss+torch multi-thread segfault — but we pin anyway
      to be safe and deterministic.
    - PROBLEM-1 fix (conversation memory): each browser session sends a stable
      session_id (a UUID generated on page load). We keep one ConversationBuffer
      per session_id server-side, so history persists across requests instead of
      being lost when a new chain instance would otherwise be built per call.
    - The big HTML pages live in src/api/pages.py; the Python here owns the API.
"""

import os

# Pin OpenMP to a single thread before any faiss/torch/sentence-transformers
# import happens (those are imported lazily below, but env must be set first).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import dataclasses  # noqa: E402
import re  # noqa: E402
from typing import Any  # noqa: E402

import requests  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.config import load_config  # noqa: E402
from src.generation.llm_client import OllamaClient  # noqa: E402

# --------------------------------------------------------------------------- #
# Module-level state
# --------------------------------------------------------------------------- #
# A single mutable dict holds the long-lived objects the handlers need. Keeping
# it flat (rather than scattering globals) makes startup wiring and the lazy
# caches easy to read in one place.
state: dict[str, Any] = {
    "config": None,
    "client": None,  # OllamaClient (base model)
    "mlx_client": None,  # MLXClient (LoRA-fine-tuned model), built lazily
    "mlx_unavailable": False,  # True once we've determined no adapter is usable
    "stores": {},  # knowledge_base -> native FaissStore (lazily loaded)
    "errors": {},  # knowledge_base -> reason string when a load failed
    "patients": None,  # cached list[ClinicalPatient] (lazily loaded)
}

# session_id -> ConversationBufferMemory. The whole point of PROBLEM-1: history
# is keyed by the browser session, not rebuilt per request.
conversation_sessions: dict[str, Any] = {}

# Default knowledge base for this deployment.
DEFAULT_KB = "ophthalmology"

# Minimum top-1 cosine score for retrieved context to count as on-topic. Below
# this the question is treated as out-of-domain: we inject NO context and let the
# model answer from its own knowledge (so general questions like "what is the
# fastest F1 car?" are answered instead of being derailed by unrelated chunks).
RELEVANCE_THRESHOLD = 0.30


# --------------------------------------------------------------------------- #
# Pydantic request / response models
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    question: str
    mode: str = "rag"  # rag | finetune | combined | base
    knowledge_base: str = DEFAULT_KB
    session_id: str = "default"
    history: list[dict[str, Any]] = []  # kept for backwards-compat; unused server-side


class ChatResponse(BaseModel):
    answer: str
    mode: str
    retrieved_chunks: list[dict[str, Any]]
    latency_seconds: float
    sources: list[str]


class PriorAuthRequest(BaseModel):
    patient_id: str
    injection_date: str
    mode: str = "combined"


class PdfRequest(BaseModel):
    patient_id: str
    injection_date: str
    letter_content: str


# --------------------------------------------------------------------------- #
# FastAPI app + CORS
# --------------------------------------------------------------------------- #
app = FastAPI(title="Visentia — Ophthalmology Assistant & Prior Authorization")

# Allow-all CORS is fine here: this is a local, on-device demo served same-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Startup
# --------------------------------------------------------------------------- #
@app.on_event("startup")
def startup() -> None:
    """Load config + Ollama client, and best-effort warm the default KB store.

    The server must come up regardless of index state, so store loading is
    wrapped and any failure is recorded in state["errors"] instead of raised.
    """
    config = load_config()
    state["config"] = config

    # OllamaClient's constructor only *warns* (never raises) on a missing
    # server/model, so this is safe even when Ollama is down.
    state["client"] = OllamaClient(
        base_url=config.generation.ollama_base_url,
        model=config.generation.model_name,
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
    )

    # Warm the default KB's native store so the first query is fast and any
    # missing-index problem surfaces in the logs immediately (tolerated).
    _get_store(DEFAULT_KB)


# --------------------------------------------------------------------------- #
# Lazy native FAISS store (retrieval + prior-auth context)
# --------------------------------------------------------------------------- #
def _get_store(knowledge_base: str):
    """Return a cached native FaissStore for the KB, loading it on first use.

    Returns None and records a human-readable reason in state["errors"] when the
    store cannot be loaded (missing index, import error, anything else). Never
    raises, so callers can simply check for None.
    """
    stores = state["stores"]
    if knowledge_base in stores:
        return stores[knowledge_base]

    try:
        # Imported lazily so the app can start (e.g. to serve the static pages)
        # even if the ML stack is unavailable.
        from src.indexing.faiss_store import FaissStore

        config = state["config"]
        index_dir = os.path.join(config.index.faiss_dir, knowledge_base)
        if not os.path.exists(os.path.join(index_dir, "index.faiss")):
            raise FileNotFoundError(
                f"No index at {index_dir}. "
                f"Run: OMP_NUM_THREADS=1 python cli/build_index.py --kb {knowledge_base}"
            )

        store = FaissStore(config.index.embedding_model)
        store.load(index_dir)
        if not store.chunks:
            raise FileNotFoundError(f"Index at {index_dir} is empty.")

        stores[knowledge_base] = store
        state["errors"].pop(knowledge_base, None)
        return store
    except FileNotFoundError as error:
        state["errors"][knowledge_base] = str(error)
    except ImportError as error:
        state["errors"][knowledge_base] = f"ML stack unavailable: {error}"
    except Exception as error:  # noqa: BLE001 — keep the server alive no matter what
        state["errors"][knowledge_base] = f"Could not load store: {error}"

    return None


# --------------------------------------------------------------------------- #
# Fine-tuned model (MLX LoRA) — used by the "finetune" / "combined" modes
# --------------------------------------------------------------------------- #
def _get_finetuned_client():
    """Return the MLX fine-tuned client if a trained adapter is usable, else None.

    Built lazily on first use. Returns None on non-Apple-Silicon or before the
    adapter has been trained, so the fine-tuned modes fall back to the base model.
    """
    if state["mlx_client"] is not None:
        return state["mlx_client"]
    if state["mlx_unavailable"]:
        return None

    try:
        from src.generation.mlx_client import MLXClient

        config = state["config"]
        client = MLXClient(
            base_model=config.finetune.base_model,
            adapter_path=config.finetune.output_dir,
            temperature=config.generation.temperature,
            # Cap tighter than the base model: the adapter rambles into fake
            # citations / template questions when given a long budget, so keep
            # its answers short (clean clinical answers are only 2-4 sentences).
            max_tokens=min(220, config.generation.max_tokens),
        )
        if client.available():
            state["mlx_client"] = client
            return client
    except Exception as error:  # noqa: BLE001 — fall back to base model on any issue
        print(f"[app] Fine-tuned model unavailable: {error}")

    state["mlx_unavailable"] = True
    return None


# --------------------------------------------------------------------------- #
# Conversation memory (PROBLEM-1 fix)
# --------------------------------------------------------------------------- #
class _Message:
    """A single chat turn (mirrors LangChain message .type / .content)."""

    def __init__(self, type_: str, content: str):
        self.type = type_  # "human" or "ai"
        self.content = content


class _ChatMemory:
    """The running list of turns; mirrors LangChain's chat_memory surface."""

    def __init__(self):
        self.messages: list[_Message] = []

    def add_user_message(self, text: str) -> None:
        self.messages.append(_Message("human", text))

    def add_ai_message(self, text: str) -> None:
        self.messages.append(_Message("ai", text))


class ConversationBufferMemory:
    """A lightweight, dependency-free conversation buffer kept per session.

    Functionally the ConversationBufferMemory called for in the PROBLEM-1 fix —
    same chat_memory / load_memory_variables surface — but without pulling in (and
    emitting deprecation noise from) the heavy LangChain class on every request.
    """

    def __init__(self):
        self.chat_memory = _ChatMemory()

    def load_memory_variables(self, _inputs: dict) -> dict:
        """Return the buffered turns under the "history" key."""
        return {"history": list(self.chat_memory.messages)}


def get_or_create_memory(session_id: str) -> ConversationBufferMemory:
    """Return the conversation buffer for a session, creating it on demand.

    History is stored server-side and keyed by the browser's session_id so that
    follow-up questions ("tell me more about that") see the prior turns instead
    of starting fresh on every request.
    """
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = ConversationBufferMemory()
    return conversation_sessions[session_id]


def _render_history(memory, max_turns: int = 6) -> str:
    """Render the last few conversation turns as plain text for the prompt."""
    try:
        messages = memory.load_memory_variables({}).get("history", [])
    except Exception:  # noqa: BLE001 — memory shape is best-effort context only
        return ""
    # Keep the tail so long chats don't blow the context window.
    messages = messages[-(max_turns * 2) :]
    lines = []
    for msg in messages:
        role = "User" if getattr(msg, "type", "") == "human" else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Retrieval helper
# --------------------------------------------------------------------------- #
def _retrieve(knowledge_base: str, question: str):
    """Retrieve top-k chunks for a question.

    Returns (retrieved_chunks, context_block, error_message). On a missing index
    error_message is a non-empty hint and the other two are empty.
    """
    store = _get_store(knowledge_base)
    if store is None:
        reason = state["errors"].get(knowledge_base, "")
        message = (
            f"No index for '{knowledge_base}'. "
            f"Run: OMP_NUM_THREADS=1 python cli/build_index.py --kb {knowledge_base}"
        )
        if reason:
            message = f"{message}  ({reason})"
        return [], "", message

    config = state["config"]
    results = store.search(question, config.index.top_k_retrieval)

    # Out-of-domain guard: if even the best chunk is weakly related, treat the
    # question as general-knowledge — return no context so the model answers from
    # its own knowledge rather than awkwardly quoting unrelated ophthalmology text.
    if not results or float(results[0][1]) < RELEVANCE_THRESHOLD:
        return [], "", ""

    retrieved_chunks = [
        {
            "source": chunk.source,
            "section": getattr(chunk, "section", ""),
            "text": chunk.text[:400],
            "score": round(float(score), 3),
        }
        for chunk, score in results
    ]
    numbered = "\n\n".join(f"[{i + 1}] {chunk.text}" for i, (chunk, _s) in enumerate(results))
    return retrieved_chunks, numbered, ""


def _build_prompt(context_block: str, history_text: str, question: str) -> str:
    """Assemble the user-turn prompt from retrieved context + prior turns.

    The loosened system prompt (config.generation.system_prompt) tells the model
    how to behave; here we just lay out the materials. We explicitly say the
    context may be irrelevant so out-of-domain questions are answered from the
    model's own knowledge rather than refused.
    """
    parts: list[str] = []
    if context_block:
        parts.append(
            "Context from the ophthalmology knowledge base (may be empty or not "
            "relevant to the question — if it does not help, answer from your own "
            "knowledge):\n" + context_block
        )
    if history_text:
        parts.append("Conversation so far:\n" + history_text)
    parts.append(f"Current question: {question}")
    return "\n\n".join(parts)


# The LoRA adapter was trained on passage-completion / "what is discussed in X"
# templates, so a context-first or question-last prompt makes it echo
# "In the <topic>, the paper discusses..." and ignore the real question. It
# answers cleanly only when the question LEADS and context/history follow as
# support — so the MLX (finetune/combined) modes use this layout + a tight
# system prompt. This mirrors src/demo_compare.build_rag_prompt, validated in
# the notebooks.
FINETUNED_SYSTEM_PROMPT = (
    "You are a clinical ophthalmology assistant. Answer the user's question "
    "directly and concisely (2-5 sentences) using correct medical terminology — "
    "disease names, drug names, OCT findings, codes. Do NOT restate or rephrase "
    "the question. If reference material is provided, base your answer on it. "
    "Do not add disclaimers or tell the patient to see a specialist."
)


def _build_finetuned_prompt(context_block: str, history_text: str, question: str) -> str:
    """Question-first prompt for the fine-tuned adapter (see FINETUNED_SYSTEM_PROMPT)."""
    parts: list[str] = [question]
    if history_text:
        parts.append("Earlier conversation (for reference only):\n" + history_text)
    if context_block:
        parts.append("Reference material from the ophthalmology knowledge base:\n" + context_block)
    return "\n\n".join(parts)


# The adapter occasionally appends training-data artifacts after a good answer:
# a fake academic citation, a "References" header, or a dangling template
# question ("What is the pathophysiology of ...?"). Trim those trailing lines so
# the chat shows the clean clinical answer only.
_CITATION_RE = re.compile(r"\b(19|20)\d{2}\b.*\b(journal|et al|doi|vol\.|pp\.|pmid)", re.I)
_HEADER_RE = re.compile(r"^\s*(references|bibliography|citations?)\b", re.I)
_TRAILING_Q_RE = re.compile(r"\n+\s*(what|how|why|when|where|which)\b[^\n]*\?\s*$", re.I)


def _clean_finetuned_answer(text: str) -> str:
    """Strip trailing citation / template-question artifacts from a fine-tuned answer."""
    kept: list[str] = []
    for line in text.split("\n"):
        if _CITATION_RE.search(line) or _HEADER_RE.match(line):
            break  # citation/references mark the start of the junk tail
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    cleaned = _TRAILING_Q_RE.sub("", cleaned).strip()
    return cleaned or text.strip()


# --------------------------------------------------------------------------- #
# /chat
# --------------------------------------------------------------------------- #
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Answer a question with server-side conversation memory.

    Mode matrix:
      - rag      : retrieve from the KB + base model (grounded).
      - finetune : no retrieval + LoRA-fine-tuned model (domain weights).
      - combined : retrieve from the KB + LoRA-fine-tuned model.
      - base     : no retrieval + base model.
    The fine-tuned modes fall back to the base model when no adapter is trained.
    All modes share the loosened system prompt and per-session history, so
    follow-ups work and out-of-domain questions are handled gracefully.
    """
    config = state["config"]
    mode = req.mode
    uses_retrieval = mode in ("rag", "combined")
    uses_finetuned = mode in ("finetune", "combined")
    memory = get_or_create_memory(req.session_id)
    history_text = _render_history(memory)

    retrieved_chunks: list[dict[str, Any]] = []
    context_block = ""

    if uses_retrieval:
        retrieved_chunks, context_block, error = _retrieve(req.knowledge_base, req.question)
        if error:
            return JSONResponse(status_code=503, content={"detail": error})

    # Out-of-domain guard for the fine-tuned modes: the adapter only knows
    # ophthalmology, so on a general question (e.g. "fastest F1 car?") it
    # hallucinates. If nothing relevant is in the KB, route the turn to the base
    # model, which answers general questions correctly. For combined, an empty
    # context already signals out-of-domain; for finetune (no retrieval), probe.
    out_of_domain = False
    if uses_finetuned:
        if uses_retrieval:
            out_of_domain = not context_block
        else:
            _, probe_block, _ = _retrieve(req.knowledge_base, req.question)
            out_of_domain = not probe_block
    use_finetuned_now = uses_finetuned and not out_of_domain

    # The fine-tuned adapter needs a question-first prompt + tight system prompt
    # (otherwise it echoes its training template); the base model keeps the
    # context-first layout that works well for it.
    if use_finetuned_now:
        prompt = _build_finetuned_prompt(context_block, history_text, req.question)
        gen_system_prompt = FINETUNED_SYSTEM_PROMPT
    else:
        prompt = _build_prompt(context_block, history_text, req.question)
        gen_system_prompt = config.generation.system_prompt

    # Pick the generator: the fine-tuned MLX model for finetune/combined (when an
    # adapter exists and the question is in-domain), otherwise the base model.
    base_client = state["client"]
    gen_client = base_client
    if use_finetuned_now:
        ft_client = _get_finetuned_client()
        if ft_client is not None:
            gen_client = ft_client

    answer, latency, _tokens = gen_client.generate(prompt, system_prompt=gen_system_prompt)

    # If the fine-tuned model erred, fall back to the base model so the demo
    # never surfaces an error string.
    if gen_client is not base_client and answer.startswith("<error"):
        answer, latency, _tokens = base_client.generate(prompt, system_prompt=gen_system_prompt)
        gen_client = base_client

    # Trim the adapter's trailing citation / template-question artifacts.
    if gen_client is not base_client:
        answer = _clean_finetuned_answer(answer)

    # Persist this turn so the next request sees it.
    memory.chat_memory.add_user_message(req.question)
    memory.chat_memory.add_ai_message(answer)

    sources = list(dict.fromkeys(c["source"] for c in retrieved_chunks))
    return ChatResponse(
        answer=answer,
        mode=mode,
        retrieved_chunks=retrieved_chunks,
        latency_seconds=round(latency, 3),
        sources=sources,
    )


# --------------------------------------------------------------------------- #
# /patients  — list FHIR-derived clinical patients
# --------------------------------------------------------------------------- #
def _load_patients(force: bool = False):
    """Load (and cache) the clinical patients parsed from the FHIR bundles."""
    if state["patients"] is not None and not force:
        return state["patients"]
    from src.scraper.fhir_parser import load_all_patients

    config = state["config"]
    patients = load_all_patients(config.data.fhir_patients_dir)
    state["patients"] = patients
    return patients


@app.get("/patients")
def patients():
    """Return all clinical patients (full ClinicalPatient fields) as JSON."""
    try:
        people = _load_patients()
    except Exception as error:  # noqa: BLE001
        return JSONResponse(
            status_code=500,
            content={"detail": f"Could not load FHIR patients: {error}"},
        )
    return [dataclasses.asdict(p) for p in people]


def _find_patient(patient_id: str):
    """Return the ClinicalPatient with this id, or None."""
    for person in _load_patients():
        if person.patient_id == patient_id:
            return person
    return None


# --------------------------------------------------------------------------- #
# /generate-prior-auth  — draft letter + criteria assessment
# --------------------------------------------------------------------------- #
@app.post("/generate-prior-auth")
def generate_prior_auth_endpoint(req: PriorAuthRequest):
    """Generate a prior-authorization letter + criteria checklist for a patient."""
    from src.prior_auth.generator import generate_prior_auth

    patient = _find_patient(req.patient_id)
    if patient is None:
        return JSONResponse(
            status_code=404, content={"detail": f"No patient with id '{req.patient_id}'."}
        )

    # The ophthalmology store provides payer/treatment criteria as context for
    # the letter. It is optional — the generator falls back gracefully if absent.
    store = _get_store(DEFAULT_KB)
    result = generate_prior_auth(patient, req.injection_date, store, state["client"])
    return dataclasses.asdict(result)


# --------------------------------------------------------------------------- #
# /generate-pdf  — render the (possibly edited) letter to a clinical PDF
# --------------------------------------------------------------------------- #
@app.post("/generate-pdf")
def generate_pdf_endpoint(req: PdfRequest):
    """Render a prior-authorization PDF from the reviewed letter content."""
    from src.prior_auth.generator import (
        PriorAuthResult,
        check_criteria,
        determine_approval_likelihood,
    )
    from src.prior_auth.pdf_generator import generate_prior_auth_pdf

    patient = _find_patient(req.patient_id)
    if patient is None:
        return JSONResponse(
            status_code=404, content={"detail": f"No patient with id '{req.patient_id}'."}
        )

    # Re-derive the criteria/likelihood so the PDF assessment matches the record,
    # but use the physician-reviewed letter content provided by the UI.
    checklist = check_criteria(patient, patient.payer)
    likelihood, color, message = determine_approval_likelihood(checklist)
    result = PriorAuthResult(
        patient_id=patient.patient_id,
        fhir_reference=patient.fhir_reference,
        letter=req.letter_content,
        criteria_checklist=checklist,
        approval_likelihood=likelihood,
        approval_color=color,
        approval_message=message,
    )

    pdf_bytes = generate_prior_auth_pdf(patient, result, req.injection_date)
    last_name = patient.name.split()[-1] if patient.name else "patient"
    payer = (patient.payer or "payer").split()[0]
    filename = f"prior_auth_{last_name}_{payer}_{req.injection_date}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --------------------------------------------------------------------------- #
# /modes, /health, /results
# --------------------------------------------------------------------------- #
@app.get("/modes")
def modes():
    """List the answering modes the chatbot can choose between."""
    return [
        {"id": "rag", "name": "RAG", "description": "FAISS retrieval + base model"},
        {"id": "finetune", "name": "Fine-tuned", "description": "LoRA-adapted model, no retrieval"},
        {"id": "combined", "name": "Combined", "description": "Fine-tuned model + retrieval"},
    ]


@app.get("/health")
def health():
    """Report liveness plus quick Ollama + index-loaded checks."""
    ollama_ok = False
    client = state["client"]
    if client is not None:
        base = client.base_url
        tags_url = base[: -len("/v1")] if base.endswith("/v1") else base
        tags_url = tags_url.rstrip("/") + "/api/tags"
        try:
            r = requests.get(tags_url, timeout=5)
            ollama_ok = r.status_code == 200
        except requests.exceptions.RequestException:
            ollama_ok = False

    return {
        "status": "ok",
        "ollama": ollama_ok,
        "index_loaded": len(state["stores"]) > 0,
        "knowledge_base": DEFAULT_KB,
    }


@app.get("/results/{experiment}")
def results(experiment: str):
    """Return results/{experiment}/evaluation.json, or 404 with a hint."""
    import json

    path = os.path.join("results", experiment, "evaluation.json")
    if not os.path.exists(path):
        return JSONResponse(
            status_code=404,
            content={
                "detail": (
                    f"No evaluation results at {path}. Run the evaluation for '{experiment}' first."
                )
            },
        )
    with open(path) as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
@app.get("/", response_class=RedirectResponse)
def index():
    """Send the root to the chatbot demo."""
    return RedirectResponse(url="/chatbot")


@app.get("/chatbot", response_class=HTMLResponse)
def chatbot_page():
    """Serve the ophthalmology assistant single-page app."""
    from src.api.pages import get_chatbot_html

    return HTMLResponse(get_chatbot_html())


@app.get("/prior-auth", response_class=HTMLResponse)
def prior_auth_page():
    """Serve the prior-authorization generator single-page app."""
    from src.api.pages import get_prior_auth_html

    return HTMLResponse(get_prior_auth_html())
