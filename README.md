# Local-First RAG + Fine-Tuning Comparison Pipeline

A reproducible, **fully on-device** NLP pipeline that compares three answer-generation
approaches — **RAG-only**, **Fine-tuned-only**, and **Combined** — over any
configurable knowledge base. Point it at a corpus, chunk + embed + index it, fine-tune
a small local model with LoRA, and benchmark retrieval, generation, grounding, and
efficiency side by side.

Everything runs locally: embeddings, the vector store, fine-tuning, and inference.
Nothing leaves the machine — which makes the pipeline reproducible, offline-capable,
and safe for sensitive corpora.

## From research-paper conversations to a domain-agnostic pipeline

This project started as **"Fine-Tuning Language Models for Research Paper
Conversations"** — a staged pipeline for question answering, summarization, and
retrieval over **arXiv research papers** (scrape metadata + PDFs, embed abstracts,
build a semantic retrieval baseline, prototype a paper-conversation system).

It has since been **generalized into a domain-agnostic engine**:

- **The domain became configurable.** The same scrape → chunk → embed → index →
  fine-tune → evaluate pipeline now runs over **any knowledge base** selected with a
  `--kb` flag. The original arXiv research corpus lives on as the `papers` KB; a
  curated `ophthalmology` KB was added as a worked clinical example.
- **A document workflow was added.** Beyond conversational Q&A, the pipeline gained a
  **prior-authorization** workflow that reads structured records, drafts a
  document, scores criteria, and exports a **PDF** — showing the same retrieval +
  generation core driving a structured, form-like task rather than chat.
- **It was productized.** The ophthalmology KB and the prior-auth
  workflow are packaged into a concrete reference application — see
  [**Visentia**](#visentia--the-reference-application) at the end.

Under the hood the engine is unchanged across domains: configurable KBs, three answer
engines, on-device serving, and a four-family evaluation harness.

### Knowledge bases

The same pipeline supports multiple knowledge bases for the RAG-vs-fine-tuning
comparison, each selected with `--kb <name>`:

- **`papers`** — the original arXiv research corpus (metadata + PDFs via `cli/scrape.py`).
- **`ophthalmology`** — a curated retinal-care KB (AMD, diabetic retinopathy / DME,
  glaucoma, OCT findings, anti-VEGF drugs, ICD-10 / CPT coding, payer criteria),
  shipped as text in `data/ophthalmology/` so it works with no scraping. Used by the
  Visentia demo.
- **`prior_auth`** — prior-authorization PDFs (drop files into `data/prior_auth/`).

### Stack

The reference target is a **MacBook Pro M3 Pro (18 GB, Apple Silicon)**:

- **MLX** for LoRA fine-tuning (Apple Silicon / Metal native).
- **Ollama** serving **Llama 3.2 3B** at `localhost:11434` (OpenAI-compatible `/v1` API).
- **sentence-transformers/all-MiniLM-L6-v2** embeddings.
- **faiss-cpu** vector store.
- **LangChain** orchestration, **FastAPI** + an embedded vanilla-JS UI.
- **PyMuPDF** parsing, **arxiv** scraping.
- **sacrebleu / rouge-score / bert-score / nltk** for evaluation.

There is **no CUDA** and **no bitsandbytes** anywhere in this project.

---

## Quick Start

Five commands to get the API + UI running. (Install [Ollama](https://ollama.com)
natively on the Mac host first.) The `ophthalmology` knowledge base and the FHIR
patient fixtures ship in the repo, so there is nothing to scrape — it makes the most
convenient runnable example; swap `--kb papers` (after scraping) for the research
corpus or `--kb prior_auth` for your own PDFs.

```bash
ollama pull llama3.2:3b && ollama serve                       # 1. serve Llama 3.2 3B locally
pip install -r requirements.txt                               # 2. install Python deps
OMP_NUM_THREADS=1 python cli/build_index.py --kb ophthalmology  # 3. chunk, embed, index the KB
OMP_NUM_THREADS=1 uvicorn src.api.app:app --port 8000         # 4. start the API + UI
open http://localhost:8000/chatbot                            # 5. open the assistant
#                                  /prior-auth                 #    ...and the prior-auth tool
```

> Run `ollama serve` in its own terminal (it blocks). On first launch the API
> downloads the `all-MiniLM-L6-v2` embedding model (~80 MB). `OMP_NUM_THREADS=1`
> keeps faiss-cpu + torch from contending for OpenMP threads on macOS.

---

## Full Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Ollama natively on the Mac host and pull the model
ollama pull llama3.2:3b
ollama serve            # keep running in a separate terminal
```

**NLTK data.** Some generation metrics (BLEU tokenization) use NLTK. If you hit a
missing-resource error, download the tokenizer once:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

**Apple Silicon dependency note.** On Apple Silicon the venv typically resolves
**newer compatible versions** than the pins in `requirements.txt` —
**langchain 1.x** (with `langchain-classic` and `langchain-huggingface`),
`faiss-cpu`, and **numpy 2.x**. This is expected: the code targets the **public
APIs**, not exact versions, so the newer resolution works.

---

## Knowledge base

Pick any knowledge base with `--kb <name>`. The `ophthalmology` KB ships in the repo
(`data/ophthalmology/`), so the Quick Start works with no scraping. To refresh or
expand a KB, harvest a corpus from trusted public sources (Wikipedia plain-text
extracts + arXiv abstracts) and re-index:

```bash
python cli/scrape.py --kb ophthalmology          # → data/ophthalmology/*.txt (wiki + arxiv)
OMP_NUM_THREADS=1 python cli/build_index.py --kb ophthalmology --rebuild
```

The three configured KBs:

- **`papers`** — the original arXiv research corpus (`cli/scrape.py --kb papers` pulls PDFs).
- **`ophthalmology`** — curated retinal-disease, anti-VEGF, OCT, prior-auth,
  step-therapy, Medicare, and formulary topics (ships in the repo).
- **`prior_auth`** — drop prior-authorization PDFs into `data/prior_auth/`.

Build any of them with `python cli/build_index.py --kb <name> --rebuild`. All
parsing, embedding, indexing, and inference happen **on-device** — nothing leaves the
machine.

---

## Fine-tuning (MLX LoRA)

> Fine-tuning requires **Apple Silicon** (MLX runs on Metal). It is **not**
> containerized — run it on the Mac host.

```bash
# 1. Turn the indexed KB chunks into JSONL chat training/eval examples
OMP_NUM_THREADS=1 python cli/prepare_data.py --kb ophthalmology

# 2. Fine-tune Llama 3.2 3B with LoRA via MLX (rank 8, 8 layers, 1000 iters)
OMP_NUM_THREADS=1 python cli/finetune.py --kb ophthalmology

# 3. Plot train + validation loss over iterations
python cli/plot_training.py        # → results/training_curves.png
```

- Training data lands in `data/train/` (train/valid JSONL).
- The **LoRA adapter** lands in `models/finetuned_<kb>/` (adapter weights
  only, ~14 MB — not a full model copy), alongside `training_log.txt` and
  `training_losses.json`.
- The adapter is served by `MLXClient` (`src/generation/mlx_client.py`): the
  **Fine-tuned** and **Combined** modes load it on first use, while
  **RAG/Base** use the base model via Ollama. If no adapter is present, those
  modes fall back to the base model automatically.

LoRA trains a tiny fraction of the parameters (rank-8 adapters on 8 layers), so it
fits comfortably in 18 GB and avoids catastrophic forgetting of the base model's
general ability.

> **Note on training data.** `data_prep.py` builds *self-supervised* examples
> (passage continuation + section Q&A) from the corpus. This adapts the model's
> domain vocabulary/style and the loss converges cleanly, but it is weak
> supervision — for the strongest **Fine-tuned** answers, swap in instruction-style
> Q&A pairs and retrain. **RAG remains the highest-quality mode.**

---

## Run experiments

`run_experiment.py` runs one or all of the three approaches against a knowledge
base and writes per-mode predictions.

```bash
OMP_NUM_THREADS=1 python cli/run_experiment.py --mode all --kb ophthalmology
# modes: all | rag_only | finetune_only | combined
```

| Mode             | What it does                                                            |
| ---------------- | ----------------------------------------------------------------------- |
| `rag_only`       | Retrieve top-k chunks from FAISS, stuff into the prompt, base model.    |
| `finetune_only`  | No retrieval — the LoRA-adapted model answers from learned weights.     |
| `combined`       | Retrieval **and** the fine-tuned model together.                        |

Results land under `results/`:

```
results/rag_only/        results/finetune_only/        results/combined/
results/comparison/      # side-by-side metric comparison across modes
```

Score a single experiment:

```bash
OMP_NUM_THREADS=1 python cli/evaluate.py --experiment rag_only
```

> A domain evaluation set (gold Q&A pairs) is not yet included, so the
> comparison notebooks fall back to clearly-labeled illustrative examples until
> you add one and run the experiments above.

---

## Notebooks

Generate the seven analysis notebooks, then run them in order **01 → 07**
(launch Jupyter from the project venv so the kernel resolves `src` imports):

```bash
python src/create_notebooks.py
OMP_NUM_THREADS=1 jupyter notebook        # Kernel → Restart & Run All
```

```
notebooks/01_data_exploration   ...   notebooks/06_comparison   notebooks/07_pipeline_overview
```

They walk from raw-data exploration → indexing & retrieval → fine-tuning (with the
**real train/validation loss curve**) → the cross-approach comparison → a
full-system pipeline diagram. Every notebook is written for a non-technical
reader and runs end-to-end with no Ollama required. Re-running
`create_notebooks.py` regenerates all seven from source.

---

## Project structure

```
research_qa/                     (repo root)
├── README.md
├── ARCHITECTURE.md
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── .gitignore
├── pyproject.toml               # ruff + pytest config
├── requirements-dev.txt         # test/lint/hygiene tooling
├── .pre-commit-config.yaml      # ruff, nbstripout, basic hooks
├── Makefile                     # install / test / lint / demo targets
├── conftest.py                  # pytest fixtures + OMP thread pin
├── .github/workflows/ci.yml     # lint (ubuntu) + tests (macOS)
├── config/
│   ├── base.yaml
│   ├── rag_only.yaml
│   ├── finetune_only.yaml
│   └── combined.yaml
├── data/
│   ├── ophthalmology/          # ophthalmology KB source: ophthalmology_knowledge.txt (tracked)
│   ├── fhir_patients/          # 5 FHIR R4 patient bundles (tracked fixtures)
│   ├── papers/                 # scraped arXiv PDFs (original research KB)
│   ├── prior_auth/             # drop prior-auth PDFs here (KB)
│   ├── processed/              # cleaned + chunked text (generated)
│   ├── train/                  # JSONL training examples
│   └── eval/                   # JSONL eval examples
├── faiss_indexes/
│   ├── ophthalmology/          # native FaissStore at faiss_indexes/<kb>/
│   │   └── langchain/          # LangChain index at faiss_indexes/<kb>/langchain/
│   ├── papers/
│   └── prior_auth/
├── models/
│   └── finetuned_ophthalmology/ # LoRA adapter (~14 MB) + training_log + losses
├── results/
│   ├── rag_only/
│   ├── finetune_only/
│   ├── combined/
│   └── comparison/
├── src/
│   ├── config.py
│   ├── scraper/                 # arxiv_scraper, web_scraper, pdf_parser, text_cleaner, fhir_parser
│   ├── indexing/                # chunker, embedder, faiss_store
│   ├── finetuning/              # data_prep, train_mlx, loss_plot, quantize
│   ├── rag/                     # retriever, chain
│   ├── generation/              # llm_client (Ollama), mlx_client (LoRA adapter)
│   ├── prior_auth/              # generator (criteria + letter), pdf_generator
│   ├── evaluation/              # retrieval_metrics, generation_metrics,
│   │                            #   rag_metrics, efficiency_metrics,
│   │                            #   create_eval_data, evaluator
│   ├── api/                     # app.py (FastAPI) + pages.py (chatbot + prior-auth UIs)
│   └── create_notebooks.py
├── notebooks/                   # 01_data_exploration ... 06_comparison, 07_pipeline_overview
├── cli/
│   ├── scrape.py               # web corpus (ophthalmology) or arXiv PDFs (papers)
│   ├── build_index.py
│   ├── prepare_data.py
│   ├── finetune.py
│   ├── plot_training.py        # train/val loss-over-iterations figure
│   ├── run_experiment.py
│   └── evaluate.py
└── tests/                       # pytest suite (149 tests, hermetic)
    ├── test_config.py
    ├── test_chunker.py
    ├── test_parser_text.py
    ├── test_faiss_store.py
    ├── test_retrieval_metrics.py
    ├── test_generation_metrics.py
    ├── test_rag_efficiency_metrics.py
    ├── test_data_prep.py
    ├── test_create_eval_data.py
    ├── test_llm_client.py
    ├── test_api.py
    ├── test_prior_auth.py       # FHIR parsing + criteria + PDF
    └── test_finetuning.py
```

---

## Development & testing

```bash
# Install runtime + dev tooling and register the git hook
make install-dev          # or: pip install -r requirements-dev.txt && pre-commit install

make test                 # run the full pytest suite (OMP_NUM_THREADS=1)
make lint                 # ruff check (no changes)
make format               # ruff format (writes changes)
make precommit            # run every pre-commit hook over the repo
```

The **149-test** suite is **hermetic**: Ollama, the network, bert-score, the MLX
fine-tuned model, and the FAISS index are all mocked (the FHIR fixtures and the
reportlab PDF path run for real, offline), so `pytest` runs offline in ~15s. Tests
that load the real embedding model are marked `@pytest.mark.slow`; service tests
would be marked `@pytest.mark.integration` (none currently require one).

Pre-commit runs ruff (lint + format), `nbstripout` (so notebooks commit without
bulky outputs), and the standard whitespace/EOF/YAML/large-file checks. CI
(`.github/workflows/ci.yml`) lints on Ubuntu and runs the suite on macOS, where
the MLX + faiss-cpu (arm64) stack installs cleanly.

> **Environment note:** `requirements.txt` is pinned to versions verified on
> Apple Silicon (Python 3.12, arm64). On this stack LangChain resolves to 1.x,
> which moves the legacy `RetrievalQA`/`ConversationalRetrievalChain` into the
> `langchain-classic` package and embeddings into `langchain-huggingface` —
> both are pinned in `requirements.txt`.

---

## Evaluation metrics

The evaluator (`src/evaluation/`) reports four families of metrics.

### Retrieval metrics (`retrieval_metrics.py`)

How good the FAISS retrieval step is, given gold-relevant chunks.

| Metric           | Meaning                                                                    |
| ---------------- | -------------------------------------------------------------------------- |
| **Precision@k**  | Fraction of the top-k retrieved chunks that are relevant.                  |
| **Recall@k**     | Fraction of all relevant chunks captured within the top-k.                 |
| **Hit@k**        | 1 if at least one relevant chunk appears in the top-k, else 0 (averaged).  |
| **MRR**          | Mean Reciprocal Rank — 1/rank of the first relevant chunk.                 |
| **nDCG@k**       | Normalized Discounted Cumulative Gain — rewards relevant chunks ranked high. |

### Generation metrics (`generation_metrics.py`)

How close the generated answer is to the reference answer.

| Metric             | Meaning                                                                  |
| ------------------ | ------------------------------------------------------------------------ |
| **BLEU-1/2/4**     | n-gram precision against the reference (unigram, bigram, 4-gram).        |
| **ROUGE-1/2/L**    | n-gram and longest-common-subsequence recall overlap.                    |
| **BERTScore**      | Embedding-based semantic similarity (precision/recall/F1).               |
| **Exact match**    | 1 if the normalized answer equals the reference exactly.                 |
| **Token F1**       | Token-overlap F1 between answer and reference.                           |

### RAG-specific metrics (`rag_metrics.py`)

Whether the answer is actually supported by the retrieved context.

| Metric                     | Meaning                                                              |
| -------------------------- | ------------------------------------------------------------------- |
| **Faithfulness**           | Degree to which answer claims are entailed by the retrieved context. |
| **Answer grounding rate**  | Fraction of answers traceable to the provided sources.              |
| **Context utilization**    | How much of the retrieved context the answer actually draws on.     |

### Efficiency metrics (`efficiency_metrics.py`)

The on-device cost of serving.

| Metric                              | Meaning                                       |
| ----------------------------------- | --------------------------------------------- |
| **Latency** — mean / median / p95 / p99 | End-to-end response time distribution.   |
| **Tokens/sec**                      | Sustained generation throughput.              |
| **RSS memory**                      | Resident set size (peak process memory).      |

---

## Key Design Decisions

- **Why MLX (not PyTorch) for fine-tuning** — MLX is Apple Silicon native and
  runs on Metal, roughly **2–3× faster than PyTorch on the M3** for this
  workload. It is the right tool for an on-device, Mac-first training loop. No
  CUDA is involved anywhere.

- **Why LoRA** — LoRA trains low-rank adapters instead of full weights, roughly
  **~300× fewer trainable parameters**. That fits well within **18 GB**, trains
  quickly, produces a tiny ~14 MB adapter, and **avoids catastrophic
  forgetting** of the base model's general capabilities.

- **Why FAISS, local** — keeping the vector store **on-device** keeps the corpus
  private, the pipeline reproducible, and serving free of external dependencies.
  `faiss-cpu` is more than fast enough for thousands of chunks and needs no
  external service.

- **Why 500 / 100 chunking** — chunks of ~500 tokens with ~100-token overlap is
  an empirical sweet spot: **too small** loses surrounding context and answers
  become incoherent; **too large** dilutes embeddings and hurts retrieval
  precision. The overlap preserves continuity across chunk boundaries.

- **Why `all-MiniLM-L6-v2` embeddings** — at ~**80 MB** it is small and fast on
  CPU/MPS, yet delivers strong retrieval quality at the scale of **thousands of
  chunks**. It downloads quickly and runs entirely on-device.

- **Why Ollama, not SGLang (locally)** — Ollama has the **best M3 compatibility
  today** and is trivial to run natively on the Mac. **SGLang is the documented
  production serving path** (structured generation, prefix caching, higher
  throughput) — because both expose an OpenAI-compatible `/v1` API, swapping them
  requires only a base-URL change. See [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## Visentia — the reference application

**Visentia** ("Intelligence Powered Eye Care") is the concrete healthcare
application built on top of the general pipeline above. It runs the `ophthalmology`
knowledge base through the same RAG / Fine-tuned / Combined engine and exposes **two
demo surfaces**:

1. **Ophthalmology Assistant** (`/chatbot`) — a conversational Q&A assistant over the
   retinal-care knowledge base, with **server-side conversation memory** and the
   three-way answer engine (**RAG**, **Fine-tuned**, **Combined**).
2. **Prior Authorization** (`/prior-auth`) — reads **FHIR R4** patient records,
   drafts a payer-specific prior-auth letter, scores the coverage criteria
   (green / amber / red), and exports a clinical **PDF**.

| Route | What it does |
| ----- | ------------ |
| **`/chatbot`** | Ophthalmology Q&A. Switch between **RAG / Fine-tuned / Combined**; follow-up questions work (server-side session memory); ophthalmology questions are grounded in retrieved context with sources, general questions are answered from the model's knowledge, and out-of-scope patient specifics are politely declined. |
| **`/prior-auth`** | Pick a FHIR patient → set an injection date → **Generate**. Produces a payer-specific letter, a green/amber/red criteria checklist (e.g. Medicare step-therapy review), and an **Approve & Download PDF** clinical document. |

**Why on-device matters here.** Because clinical and prior-authorization documents
are PHI-adjacent, the local-first design is also a **HIPAA-safe** posture: embeddings,
the vector store, fine-tuning, and inference all run on the machine, so **PHI never
leaves the device**. See the HIPAA posture notes in
[`ARCHITECTURE.md`](./ARCHITECTURE.md).
