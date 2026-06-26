# Architecture

How the pipeline is put together: ingestion and indexing, the three answer modes,
how a chat request flows, how the LoRA fine-tune is trained and served, and how
the local stack maps onto production.

Everything runs on-device — scraping, embedding, indexing, fine-tuning, and
inference all happen on the same machine, which keeps the pipeline reproducible
and offline-capable.

## System diagram

```
                            chat query path  (/chatbot)
  ┌────────┐   POST /chat   ┌──────────────────────────┐
  │  User  │ ─────────────▶ │   FastAPI :8000          │  (src/api/app.py)
  └────────┘  session_id    │  • per-session memory    │
                            │  • relevance threshold   │
                            └───────┬──────────┬───────┘
                  retrieve (rag/    │          │  generate
                   combined)        ▼          ▼
                 ┌────────────────────┐   ┌──────────────────────────────────┐
                 │ native FaissStore  │   │  rag/base  → Ollama :11434        │
                 │ faiss_indexes/     │   │             Llama 3.2 3B (/v1)    │
                 │ papers/            │   │  finetune/ → MLXClient            │
                 │ → (chunk, score)   │   │  combined    base + LoRA adapter  │
                 └────────────────────┘   └──────────────────────────────────┘

         ingestion (offline)                       fine-tuning (offline, Apple Silicon)
  arXiv PDFs ─▶ pdf_parser ─▶ text_cleaner             chunks ─▶ data_prep ─▶ JSONL
                      │                                              │
                      ├─▶ chunker ─▶ FaissStore (native + LangChain) ▼
                      │     faiss_indexes/papers/             MLX LoRA (rank 8, 8 layers,
                      │                                        1000 iters) ─▶ adapter ~14 MB
                                                               models/finetuned_papers/
```

The live chat path is intentionally light: the API retrieves against the native
`FaissStore` (which returns real similarity scores for the context panel) and
assembles the prompt itself, so conversation memory and the out-of-domain
relevance threshold behave identically across all modes. The LangChain
`RetrievalQA` chain (`src/rag/chain.py`) backs the offline experiment harness
(`cli/run_experiment.py`). The fine-tuning lane is Apple-Silicon only (MLX/Metal);
its adapter is served by `MLXClient` for the fine-tuned and combined modes.

## Components (`src/`)

| Module | Responsibility |
| ------ | -------------- |
| `config.py` | Loads layered YAML config (`config/base.yaml` + per-mode overrides) into typed settings. |
| `scraper/arxiv_scraper` | Pulls research-paper PDFs from arXiv. |
| `scraper/pdf_parser` | Extracts text from PDFs (PyMuPDF). |
| `scraper/text_cleaner` | Normalizes extracted text (de-hyphenation, headers/footers, LaTeX artifacts). |
| `indexing/chunker` | Splits cleaned text into ~500-char chunks with ~100-char overlap. |
| `indexing/embedder` | Embeds chunks with `all-MiniLM-L6-v2` (sentence-transformers). |
| `indexing/faiss_store` | Builds/loads the native FAISS index at `faiss_indexes/papers/`; returns `(chunk, score)`. |
| `rag/retriever` | Thin native-FAISS retrieval facade (chunks + numbered context). |
| `rag/chain` | LangChain `RetrievalQA` over `faiss_indexes/papers/langchain/` (experiment harness). |
| `generation/llm_client` | `OllamaClient` — OpenAI-compatible client for the base model via Ollama `/v1` (swappable to SGLang). |
| `generation/mlx_client` | `MLXClient` — loads base + LoRA adapter via mlx-lm; serves the fine-tuned model (lazy, graceful). |
| `finetuning/data_prep` | Turns chunks into JSONL chat training/eval examples (`data/train/`). |
| `finetuning/train_mlx` | Runs MLX LoRA fine-tuning; streams losses; writes the adapter + logs. |
| `finetuning/loss_plot` | Parses the training log → train/validation loss-over-iterations figure. |
| `finetuning/quantize` | Optional quantization helpers. |
| `evaluation/*` | Retrieval, generation, RAG-specific, and efficiency metrics + the `evaluator` orchestrator. |
| `api/app.py` | FastAPI app: `/chat`, `/modes`, `/health`, `/results`, page routes. |
| `api/pages.py` | The `/chatbot` single-page app (offline vanilla JS). |

## The three answer modes

All three answer the same questions over the same corpus; they differ in what
knowledge the model draws on and which model serves the answer.

| Mode | Retrieval | Model | Path |
| ---- | --------- | ----- | ---- |
| `rag` | top-k FAISS | base (Ollama) | embed → FAISS → stuff context → base Llama 3.2 3B → answer + sources |
| `finetune` | none | LoRA-adapted (MLX) | LoRA-adapted Llama 3.2 3B answers from adapted weights |
| `combined` | top-k FAISS | LoRA-adapted (MLX) | retrieval **and** the fine-tuned model together |

`base` (no retrieval, base model) is also accepted. The fine-tuned modes fall
back to the base model automatically when no adapter has been trained, so the
chatbot always works. Every mode shares the system prompt, per-session memory, and
the out-of-domain relevance threshold (below which no context is injected, so
general questions are answered from the model's own knowledge). The experiment
harness writes per-mode predictions under `results/<mode>/` and a cross-mode
comparison under `results/comparison/`.

## Data flow

### A chat query (`/chat`)

1. Look up (or create) the per-`session_id` conversation buffer.
2. Retrieve (rag/combined): embed the question, query the native FAISS index, get
   `(chunk, score)` pairs. If the top score is below the relevance threshold,
   treat the question as out-of-domain and inject no context.
3. Assemble the prompt: system prompt + retrieved context (if any) + recent turns
   + the question.
4. Generate: `OllamaClient` (base) for rag/base, or `MLXClient` (base + adapter)
   for finetune/combined, with base-model fallback.
5. Persist the turn and return the answer + retrieved chunks (with scores) +
   sources + latency.

### Fine-tuning

1. Scrape PDFs into `data/papers/` and index them.
2. Convert chunks into JSONL chat examples (`cli/prepare_data.py`).
3. Train a LoRA adapter with `mlx_lm lora` (rank 8, 8 layers, 1000 iters).
4. Write the adapter (~14 MB) + logs to `models/finetuned_papers/`.
5. Serve it via `MLXClient` for the `finetune` / `combined` modes, and plot
   train/validation loss with `cli/plot_training.py`.

## Production

Locally, Ollama serves the base Llama 3.2 3B (best M3 compatibility, trivial to
run natively on the Mac); the LoRA adapter is served through MLX. In production
the base-model serving layer is SGLang — both expose an OpenAI-compatible API, so
the swap is a configuration change, not a code change.

Why SGLang in production:

- Structured / constrained generation — enforce output schemas during decoding.
- RadixAttention prefix caching — reuse KV cache across requests that share a
  prefix, cutting redundant compute.
- Higher sustained throughput — continuous batching keeps the GPU saturated under
  concurrent load.

```yaml
# config: generation.ollama_base_url
#   local (M3):   http://localhost:11434/v1     ← Ollama
#   production:   http://localhost:30000/v1     ← SGLang server
```

Because both endpoints speak the OpenAI-compatible `/v1` protocol,
`generation/llm_client` is unchanged. For the fine-tuned model, production would
fuse the adapter into the base weights and serve the merged model the same way.
