# Architecture

This document describes the system design for the **Visentia ophthalmology
platform**: the two demo surfaces, how a chat request flows, how the prior-auth
generator turns a FHIR record into a clinical PDF, how the three answer modes
differ, how the LoRA fine-tune is trained and served, and how the local stack
maps onto production.

Everything runs **on-device**. Clinical and prior-authorization documents are
PHI-adjacent, so embedding, indexing, fine-tuning, and inference all happen on
the same machine — no document content is sent to any external service.

---

## Two demo surfaces

| Route | Purpose | Backend |
| ----- | ------- | ------- |
| `/chatbot` | Conversational ophthalmology Q&A with server-side session memory and a three-way answer engine (**RAG / Fine-tuned / Combined**). | `/chat`, native FAISS retrieval, Ollama or MLX generation |
| `/prior-auth` | Reads a **FHIR R4** patient record, drafts a payer-specific prior-auth letter, scores coverage criteria (green/amber/red), and exports a clinical **PDF**. | `/patients`, `/generate-prior-auth`, `/generate-pdf` |

Both are vanilla HTML/CSS/JS served from `src/api/pages.py` (no build step, no
CDN, fully offline). The Python API lives in `src/api/app.py`.

---

## System diagram

```
                            CHAT query path  (/chatbot)
  ┌────────┐   POST /chat   ┌──────────────────────────┐
  │  User  │ ─────────────▶ │   FastAPI :8000          │  (src/api/app.py)
  └────────┘  session_id    │  • per-session memory    │
                            │  • relevance threshold   │
                            └───────┬──────────┬───────┘
                  retrieve (rag/    │          │  generate
                   combined)        ▼          ▼
                 ┌────────────────────┐   ┌──────────────────────────────────┐
                 │ native FaissStore  │   │  rag/base  → Ollama :11434        │
                 │ faiss_indexes/<kb> │   │             Llama 3.2 3B (/v1)    │
                 │ → (chunk, score)   │   │  finetune/ → MLXClient            │
                 └────────────────────┘   │  combined    base + LoRA adapter  │
                                          └──────────────────────────────────┘

                          PRIOR-AUTH path  (/prior-auth)
  FHIR bundle ─▶ fhir_parser ─▶ ClinicalPatient ─▶ prior_auth/generator ─▶ pdf_generator
  data/fhir_patients/        (criteria checklist + LLM letter w/ offline fallback)   (reportlab)

                          INGESTION (offline)                 FINE-TUNING (offline, Apple-Silicon only)
  Wikipedia + arXiv ─▶ web_scraper ─▶ data/ophthalmology/*.txt    chunks ─▶ data_prep ─▶ JSONL
  PDFs ─▶ pdf_parser ─┐                       │                                │
                      ├─▶ chunker ─▶ FaissStore (native + LangChain)           ▼
  text files ─────────┘     faiss_indexes/<kb>/                       MLX LoRA (rank 8, 8 layers,
                                                                       1000 iters) ─▶ adapter ~14 MB
                                                                       models/finetuned_ophthalmology/
```

The live chat path is intentionally **light**: the API retrieves against the
**native** `FaissStore` (which returns real similarity scores for the context
panel) and assembles the prompt itself, so conversation memory and the
out-of-domain relevance threshold behave identically across all modes. The
LangChain `RetrievalQA` chain (`src/rag/chain.py`) still backs the offline
**experiment harness** (`cli/run_experiment.py`). The fine-tuning lane is
Apple-Silicon only (MLX/Metal); its adapter is served by `MLXClient` for the
fine-tuned and combined modes.

---

## Component breakdown (`src/`)

| Package / module               | Responsibility                                                                                       |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `config.py`                    | Loads layered YAML config (`config/base.yaml` + per-mode overrides) into typed settings.             |
| `scraper/web_scraper`          | Harvests the medical/insurance corpus (Wikipedia plain-text + arXiv abstracts) into `data/ophthalmology/`. |
| `scraper/arxiv_scraper`        | Pulls research-paper PDFs/abstracts from arXiv.                                                       |
| `scraper/pdf_parser`           | Extracts + cleans text from PDFs (PyMuPDF); also exposes the plain-text knowledge-base parser path.   |
| `scraper/text_cleaner`         | Normalizes extracted text (de-hyphenation, headers/footers, LaTeX, artifacts).                       |
| `scraper/fhir_parser`          | Parses FHIR R4 bundles → `ClinicalPatient` (demographics, diagnosis, drug, OCT, payer, step therapy).|
| `indexing/chunker`             | Splits cleaned text into ~500-char chunks with ~100-char overlap.                                    |
| `indexing/embedder`            | Embeds chunks with `all-MiniLM-L6-v2` (sentence-transformers).                                       |
| `indexing/faiss_store`         | Builds/loads the native FAISS index per KB at `faiss_indexes/<kb>/`; returns `(chunk, score)`.        |
| `rag/retriever`                | Thin native-FAISS retrieval facade (chunks + numbered context) for eval + generation.                |
| `rag/chain`                    | LangChain `RetrievalQA`/conversational chains over `faiss_indexes/<kb>/langchain/` (experiment harness). |
| `generation/llm_client`        | `OllamaClient` — OpenAI-compatible client for the **base** model via Ollama `/v1` (swappable to SGLang).|
| `generation/mlx_client`        | `MLXClient` — loads base + LoRA adapter via mlx-lm; serves the **fine-tuned** model (lazy, graceful). |
| `finetuning/data_prep`         | Turns chunks into JSONL **chat** training/eval examples (`data/train/`).                              |
| `finetuning/train_mlx`         | Runs MLX LoRA fine-tuning; streams losses; writes adapter + `training_log.txt` + `training_losses.json`. |
| `finetuning/loss_plot`         | Parses the training log → train/validation loss-over-iterations figure.                              |
| `finetuning/quantize`          | Optional quantization helpers.                                                                       |
| `prior_auth/generator`         | Per-payer criteria checklist, approval likelihood, and the prior-auth letter (LLM + offline fallback).|
| `prior_auth/pdf_generator`     | Renders the clinical prior-auth PDF (reportlab).                                                      |
| `evaluation/*`                 | Retrieval, generation, RAG-specific, and efficiency metrics + the `evaluator` orchestrator.          |
| `api/app.py`                   | FastAPI app: `/chat`, `/patients`, `/generate-prior-auth`, `/generate-pdf`, `/health`, page routes.  |
| `api/pages.py`                 | The `/chatbot` and `/prior-auth` single-page apps + shared nav (offline vanilla JS).                 |
| `create_notebooks.py`          | Generates the seven analysis notebooks (`01_data_exploration` … `07_pipeline_overview`).             |

---

## The three answer modes

All three answer the same questions over the same KB; they differ in what
knowledge the model draws on and which model serves the answer.

| Mode | Retrieval | Model | Path |
| ---- | --------- | ----- | ---- |
| `rag` | ✅ top-k FAISS | base (Ollama) | embed → FAISS → stuff context → base Llama 3.2 3B → answer + sources |
| `finetune` | ❌ | LoRA-adapted (MLX) | LoRA-adapted Llama 3.2 3B answers from adapted weights |
| `combined` | ✅ top-k FAISS | LoRA-adapted (MLX) | retrieval **and** the fine-tuned model together |

`base` (no retrieval, base model) is also accepted. The fine-tuned modes fall
back to the base model automatically when no adapter has been trained yet, so the
demo always works. Every mode shares the loosened system prompt, per-session
memory, and the out-of-domain relevance threshold (below which no context is
injected, so general questions are answered from the model's own knowledge).

The offline experiment harness writes per-mode predictions under `results/<mode>/`
and a cross-mode comparison under `results/comparison/`.

---

## Data flow

### (a) A chat query (`/chat`)

1. **Memory** — look up (or create) the per-`session_id` conversation buffer.
2. **Retrieve** (rag/combined) — embed the question with `all-MiniLM-L6-v2`,
   query the native FAISS index for the KB, get `(chunk, score)` pairs. If the
   top score is below the relevance threshold, treat the question as
   out-of-domain and inject **no** context.
3. **Assemble** the prompt: loosened system prompt + retrieved context (if any) +
   recent conversation turns + the question.
4. **Generate** — `OllamaClient` (base) for rag/base, or `MLXClient`
   (base + LoRA adapter) for finetune/combined, with base-model fallback.
5. **Persist** the turn to memory and **return** answer + retrieved chunks
   (with scores) + sources + latency.

### (b) Prior authorization (`/generate-prior-auth`, `/generate-pdf`)

1. **Parse** the patient's FHIR R4 bundle → `ClinicalPatient`.
2. **Retrieve** payer/treatment policy text from the ophthalmology KB as letter
   context (best-effort; empty index is fine).
3. **Generate** the letter via the LLM (deterministic template fallback offline).
4. **Score** the payer's criteria → checklist (green/amber/red) and an overall
   approval likelihood (e.g. Medicare step-therapy → amber review).
5. **Render** the reviewed letter + assessment into a clinical PDF (reportlab).

### (c) Fine-tuning

1. **Scrape/parse** the corpus into `data/ophthalmology/` and **index** it.
2. **Convert** chunks into JSONL chat examples (`cli/prepare_data.py`).
3. **Train** a LoRA adapter with `mlx_lm lora` (rank 8, 8 layers, 1000 iters).
4. **Write** the adapter (~14 MB) + logs to `models/finetuned_ophthalmology/`.
5. **Serve** it via `MLXClient` for the `finetune` / `combined` modes, and plot
   train/validation loss over iterations (`cli/plot_training.py`).

---

## Production architecture

Locally, **Ollama** serves the base Llama 3.2 3B because it has the best **M3
compatibility** today and is trivial to run natively on the Mac; the LoRA
adapter is served locally through **MLX**. In production, the base-model serving
layer is **SGLang** — both expose an **OpenAI-compatible API**, so the swap is a
configuration change, not a code change.

### Why SGLang in production

- **Structured / constrained generation** — enforce output schemas (e.g. JSON)
  during decoding, which matters for automating prior-auth decisions.
- **RadixAttention prefix caching** — reuse KV cache across requests that share a
  system prompt / prefix, cutting redundant compute.
- **Higher sustained throughput** — continuous batching keeps the GPU saturated
  under concurrent load far better than a single-stream local server.

### How to swap

```yaml
# config: generation.ollama_base_url
#   local (M3):   http://localhost:11434/v1     ← Ollama
#   production:   http://localhost:30000/v1     ← SGLang server
```

Because both endpoints speak the **OpenAI-compatible** `/v1` protocol,
`generation/llm_client` is **unchanged**. (For the fine-tuned model, production
would fuse the adapter into the base weights and serve the merged model the same
way.)

---

## HIPAA / on-device posture

All inference is local. Embeddings, the FAISS vector store, fine-tuning (MLX),
and generation (Ollama + MLX locally; self-hosted SGLang in production) run on
the machine. **PHI and PHI-adjacent prior-auth documents never leave the
machine** — no document text, embeddings, FHIR records, or queries are sent to a
third-party API. This is the core reason FAISS-local + on-device serving were
chosen over any hosted vector DB or hosted LLM API.
