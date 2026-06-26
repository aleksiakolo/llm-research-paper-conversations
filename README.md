# RAG + Fine-Tuning Comparison Pipeline (Research Papers)

A local, on-device pipeline for question answering over a corpus of arXiv machine
learning papers. It compares three ways of generating an answer — **RAG-only**,
**Fine-tuned-only**, and **Combined** — and benchmarks retrieval, generation,
grounding, and efficiency side by side.

Everything runs locally: embeddings, the FAISS vector store, LoRA fine-tuning, and
inference. Nothing leaves the machine, which keeps the pipeline reproducible and
offline-capable.

## Pipeline

```
scrape ──▶ build_index ──▶ prepare_data ──▶ finetune ──▶ run_experiment ──▶ evaluate
(arXiv)    (FAISS)          (JSONL)          (MLX LoRA)    (3 modes)          (metrics)
```

Fetch a corpus with `cli/scrape.py`, build the index, then query it through a
small chatbot (`/chatbot`) across the three modes.

## Quick start

Install [Ollama](https://ollama.com) natively first, then:

```bash
ollama pull llama3.2:3b && ollama serve              # serve Llama 3.2 3B (own terminal)
pip install -r requirements.txt
python cli/scrape.py                                 # fetch arXiv PDFs -> data/papers/
OMP_NUM_THREADS=1 python cli/build_index.py          # chunk, embed, index the papers
OMP_NUM_THREADS=1 uvicorn src.api.app:app --port 8000
open http://localhost:8000/chatbot
```

`OMP_NUM_THREADS=1` keeps faiss-cpu and torch from contending for OpenMP threads
on macOS. On first run the embedding model (`all-MiniLM-L6-v2`, ~80 MB) downloads
once.

## Knowledge base

The corpus lives in `data/papers/` (arXiv PDFs). To refresh or expand it:

```bash
python cli/scrape.py --query "retrieval augmented generation" --n 5
OMP_NUM_THREADS=1 python cli/build_index.py --rebuild
```

Parsing, embedding, indexing, and inference all happen on-device.

## Fine-tuning (MLX LoRA)

Fine-tuning requires Apple Silicon (MLX runs on Metal); it is not containerized.

```bash
OMP_NUM_THREADS=1 python cli/prepare_data.py     # chunks -> JSONL chat examples
OMP_NUM_THREADS=1 python cli/finetune.py         # LoRA via MLX (rank 8, 8 layers, 1000 iters)
python cli/plot_training.py                      # -> results/training_curves.png
```

The adapter (~14 MB, weights only) lands in `models/finetuned_papers/` alongside
`training_log.txt` and `training_losses.json`. `MLXClient` serves it for the
fine-tuned and combined modes; if no adapter is present, those modes fall back to
the base model.

`prepare_data.py` builds self-supervised examples (passage continuation + section
Q&A) from the corpus. This adapts the model's vocabulary/style; for the strongest
fine-tuned answers, swap in instruction-style Q&A pairs and retrain. RAG remains
the highest-quality mode.

## Experiments

`run_experiment.py` runs one or all three approaches and writes per-mode
predictions. The experiment configs (`config/rag_only.yaml`,
`finetune_only.yaml`, `combined.yaml`) inherit `config/base.yaml` and override
only what differs.

```bash
OMP_NUM_THREADS=1 python cli/run_experiment.py --mode all
OMP_NUM_THREADS=1 python cli/evaluate.py --experiment rag_only
```

| Mode | What it does |
| ---- | ------------ |
| `rag_only` | Retrieve top-k chunks from FAISS, stuff into the prompt, base model. |
| `finetune_only` | No retrieval — the LoRA-adapted model answers from learned weights. |
| `combined` | Retrieval and the fine-tuned model together. |

Results land under `results/<mode>/`; a roll-up is written to
`results/comparison/`. A gold Q&A set is not shipped, so `run_experiment.py`
generates a synthetic eval set from the chunks on first run.

## Notebooks

Six notebooks walk through the pipeline; run them in order. They ship with their
outputs, so the analysis renders without running anything (re-running 03/05/06
needs a trained adapter — see Fine-tuning).

| | |
|---|---|
| `01_data_exploration` | the chunked corpus: sizes, sources, samples |
| `02_indexing_and_retrieval` | embeddings + FAISS, a retrieval walk-through, a 2-D map |
| `03_finetuning_process` | base vs fine-tuned, with the real training loss curve |
| `04_rag_experiment` | grounding answers in retrieved evidence |
| `05_combined_experiment` | fine-tuning + retrieval together |
| `06_comparison` | base / RAG / fine-tuned / combined side by side, metric by metric |

```bash
OMP_NUM_THREADS=1 jupyter notebook   # Kernel -> Restart & Run All
```

## Metrics

The evaluator (`src/evaluation/`) reports four families:

- **Retrieval** — Precision@k, Recall@k, Hit@k, MRR, nDCG@k.
- **Generation** — BLEU-1/2/4, ROUGE-1/2/L, BERTScore, exact match, token F1.
- **RAG** — faithfulness, answer grounding rate, context utilization.
- **Efficiency** — latency (mean/median/p95/p99), tokens/sec, RSS memory.

## Project structure

```
config/                base.yaml + per-mode experiment overrides
data/papers/           arXiv PDFs (fetched via cli/scrape.py)
faiss_indexes/papers/  FAISS index (generated)
models/finetuned_papers/   LoRA adapter + logs (generated)
notebooks/             01-06 analysis walkthrough (ship with outputs)
results/               per-mode evaluation + comparison
src/
  config.py
  scraper/      arxiv_scraper, pdf_parser, text_cleaner
  indexing/     chunker, embedder, faiss_store
  finetuning/   data_prep, train_mlx, loss_plot, quantize
  rag/          retriever, chain
  generation/   llm_client (Ollama), mlx_client (LoRA adapter)
  evaluation/   retrieval / generation / RAG / efficiency metrics + evaluator
  api/          app.py (FastAPI) + pages.py (chatbot UI)
cli/            scrape, build_index, prepare_data, finetune, plot_training,
                run_experiment, evaluate
tests/          pytest suite (hermetic)
```

## Development & testing

```bash
make install-dev      # or: pip install -r requirements-dev.txt && pre-commit install
make test             # full pytest suite (OMP_NUM_THREADS=1)
make lint             # ruff check
make format           # ruff format
```

The suite is hermetic: Ollama, the network, bert-score, the MLX model, and the
FAISS index are mocked, so `pytest` runs offline. Tests that load the real
embedding model are marked `@pytest.mark.slow`.

## Key design decisions

- **MLX for fine-tuning** — Apple Silicon native, runs on Metal, ~2–3× faster than
  PyTorch on the M3 for this workload. No CUDA anywhere.
- **LoRA** — trains low-rank adapters instead of full weights (~300× fewer
  trainable params), fits in 18 GB, produces a ~14 MB adapter, and avoids
  catastrophic forgetting.
- **FAISS, local** — keeps the corpus private and serving dependency-free;
  `faiss-cpu` is fast enough for thousands of chunks.
- **500 / 100 chunking** — ~500-char chunks with ~100-char overlap: small enough
  for precise retrieval, large enough to keep context across boundaries.
- **`all-MiniLM-L6-v2` embeddings** — ~80 MB, fast on CPU/MPS, strong retrieval at
  this scale.
- **Ollama locally, SGLang in production** — both expose an OpenAI-compatible `/v1`
  API, so swapping is a base-URL change. See [`ARCHITECTURE.md`](./ARCHITECTURE.md).
