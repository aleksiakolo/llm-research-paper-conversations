"""FastAPI backend for the research-paper Q&A chatbot.

Serves a single chat surface (/chatbot) that answers questions over the papers
knowledge base using one of three modes: RAG, fine-tuned, or combined. The
fine-tuned modes fall back to the base model when no adapter has been trained.
"""

import os

# pin OpenMP before faiss/torch get imported (they're imported lazily below).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from src.config import load_config
from src.generation.llm_client import OllamaClient

state: dict[str, Any] = {
    "config": None,
    "client": None,  # OllamaClient (base model)
    "mlx_client": None,  # MLXClient (LoRA adapter), built lazily
    "mlx_unavailable": False,
    "stores": {},  # knowledge_base -> FaissStore (lazily loaded)
    "errors": {},  # knowledge_base -> reason string when a load failed
}

# history keyed by the browser's session_id so follow-up questions see prior turns.
conversation_sessions: dict[str, Any] = {}

DEFAULT_KB = "papers"

# minimum top-1 cosine score for retrieved context to count as on-topic. Below
# this we inject no context and let the model answer from its own knowledge, so a
# general question isn't derailed by unrelated paper excerpts.
RELEVANCE_THRESHOLD = 0.30


class ChatRequest(BaseModel):
    question: str
    mode: str = "rag"  # rag | finetune | combined | base
    knowledge_base: str = DEFAULT_KB
    session_id: str = "default"
    history: list[dict[str, Any]] = []


class ChatResponse(BaseModel):
    answer: str
    mode: str
    retrieved_chunks: list[dict[str, Any]]
    latency_seconds: float
    sources: list[str]


app = FastAPI(title="Research Paper Q&A")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    config = load_config()
    state["config"] = config

    # OllamaClient only warns (never raises) on a missing server/model.
    state["client"] = OllamaClient(
        base_url=config.generation.ollama_base_url,
        model=config.generation.model_name,
        temperature=config.generation.temperature,
        max_tokens=config.generation.max_tokens,
    )

    _get_store(DEFAULT_KB)


def _get_store(knowledge_base: str):
    """Return a cached FaissStore for the KB, loading it on first use. Returns
    None and records a reason in state["errors"] when it can't be loaded."""
    stores = state["stores"]
    if knowledge_base in stores:
        return stores[knowledge_base]

    try:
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


def _get_finetuned_client():
    """Return the MLX fine-tuned client if a trained adapter is usable, else None
    (non-Apple-Silicon, or before an adapter has been trained)."""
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
            max_tokens=min(220, config.generation.max_tokens),
        )
        if client.available():
            state["mlx_client"] = client
            return client
    except Exception as error:  # noqa: BLE001 — fall back to base model on any issue
        print(f"[app] Fine-tuned model unavailable: {error}")

    state["mlx_unavailable"] = True
    return None


class _Message:
    def __init__(self, type_: str, content: str):
        self.type = type_  # "human" or "ai"
        self.content = content


class _ChatMemory:
    def __init__(self):
        self.messages: list[_Message] = []

    def add_user_message(self, text: str) -> None:
        self.messages.append(_Message("human", text))

    def add_ai_message(self, text: str) -> None:
        self.messages.append(_Message("ai", text))


class ConversationBufferMemory:
    """A small, dependency-free per-session conversation buffer."""

    def __init__(self):
        self.chat_memory = _ChatMemory()

    def load_memory_variables(self, _inputs: dict) -> dict:
        return {"history": list(self.chat_memory.messages)}


def get_or_create_memory(session_id: str) -> ConversationBufferMemory:
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = ConversationBufferMemory()
    return conversation_sessions[session_id]


def _render_history(memory, max_turns: int = 6) -> str:
    try:
        messages = memory.load_memory_variables({}).get("history", [])
    except Exception:  # noqa: BLE001
        return ""
    messages = messages[-(max_turns * 2) :]  # keep the tail so chats don't blow context
    lines = []
    for msg in messages:
        role = "User" if getattr(msg, "type", "") == "human" else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _retrieve(knowledge_base: str, question: str):
    """Retrieve top-k chunks. Returns (chunks, context_block, error_message)."""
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

    # out-of-domain guard: a weak top score means the question isn't covered by
    # the corpus, so answer from general knowledge instead of quoting unrelated text.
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
    parts: list[str] = []
    if context_block:
        parts.append(
            "Context from the research-paper knowledge base (may be empty or not "
            "relevant — if it does not help, answer from your own knowledge):\n" + context_block
        )
    if history_text:
        parts.append("Conversation so far:\n" + history_text)
    parts.append(f"Current question: {question}")
    return "\n\n".join(parts)


# the LoRA adapter is trained on passage-completion templates, so it only answers
# cleanly when the question LEADS and context/history follow as support.
FINETUNED_SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question directly and "
    "concisely using correct terminology. Do NOT restate the question. If "
    "reference material is provided, base your answer on it."
)


def _build_finetuned_prompt(context_block: str, history_text: str, question: str) -> str:
    parts: list[str] = [question]
    if history_text:
        parts.append("Earlier conversation (for reference only):\n" + history_text)
    if context_block:
        parts.append("Reference material from the knowledge base:\n" + context_block)
    return "\n\n".join(parts)


# the adapter sometimes appends a fake citation, a "References" header, or a
# dangling template question after a good answer; trim those trailing lines.
_CITATION_RE = re.compile(r"\b(19|20)\d{2}\b.*\b(journal|et al|doi|vol\.|pp\.|pmid)", re.I)
_HEADER_RE = re.compile(r"^\s*(references|bibliography|citations?)\b", re.I)
_TRAILING_Q_RE = re.compile(r"\n+\s*(what|how|why|when|where|which)\b[^\n]*\?\s*$", re.I)


def _clean_finetuned_answer(text: str) -> str:
    kept: list[str] = []
    for line in text.split("\n"):
        if _CITATION_RE.search(line) or _HEADER_RE.match(line):
            break
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    cleaned = _TRAILING_Q_RE.sub("", cleaned).strip()
    return cleaned or text.strip()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Answer a question with server-side conversation memory.

    rag: retrieval + base model. finetune: LoRA model, no retrieval. combined:
    retrieval + LoRA model. base: base model, no retrieval. The fine-tuned modes
    fall back to the base model when no adapter is trained.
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

    # the adapter only knows the corpus, so route out-of-domain questions to the
    # base model (which handles general questions correctly).
    out_of_domain = False
    if uses_finetuned:
        if uses_retrieval:
            out_of_domain = not context_block
        else:
            _, probe_block, _ = _retrieve(req.knowledge_base, req.question)
            out_of_domain = not probe_block
    use_finetuned_now = uses_finetuned and not out_of_domain

    if use_finetuned_now:
        prompt = _build_finetuned_prompt(context_block, history_text, req.question)
        gen_system_prompt = FINETUNED_SYSTEM_PROMPT
    else:
        prompt = _build_prompt(context_block, history_text, req.question)
        gen_system_prompt = config.generation.system_prompt

    base_client = state["client"]
    gen_client = base_client
    if use_finetuned_now:
        ft_client = _get_finetuned_client()
        if ft_client is not None:
            gen_client = ft_client

    answer, latency, _tokens = gen_client.generate(prompt, system_prompt=gen_system_prompt)

    # never surface an error string: fall back to the base model.
    if gen_client is not base_client and answer.startswith("<error"):
        answer, latency, _tokens = base_client.generate(prompt, system_prompt=gen_system_prompt)
        gen_client = base_client

    if gen_client is not base_client:
        answer = _clean_finetuned_answer(answer)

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


@app.get("/modes")
def modes():
    return [
        {"id": "rag", "name": "RAG", "description": "FAISS retrieval + base model"},
        {"id": "finetune", "name": "Fine-tuned", "description": "LoRA-adapted model, no retrieval"},
        {"id": "combined", "name": "Combined", "description": "Fine-tuned model + retrieval"},
    ]


@app.get("/health")
def health():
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


@app.get("/", response_class=RedirectResponse)
def index():
    return RedirectResponse(url="/chatbot")


@app.get("/chatbot", response_class=HTMLResponse)
def chatbot_page():
    from src.api.pages import get_chatbot_html

    return HTMLResponse(get_chatbot_html())
