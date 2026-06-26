# Weekly Report — Week 3 (May 30–31)

**Hours:** 21:10
**Focus:** consolidating the codebase into a clean two-track architecture, turning RAG evaluation into a structured, metric-driven pass, and running the first real RAG-vs-fine-tuning comparison.

## Objectives

1. Consolidate the two-track (RAG / fine-tuning) architecture.
2. Move RAG evaluation from prototype testing to structured evaluation.
3. Complete evaluation prep on both branches and run the first structured comparison.
4. Begin moving artifacts into documentation/report-ready form.

## Work completed

**Architecture consolidation (`src/`, `src/config.py`, `config/`).** Reorganized the project into clear packages — `scraper/`, `indexing/`, `rag/`, `generation/`, `finetuning/`, `evaluation/`, `api/`. Centralized all settings in typed dataclasses (`DataConfig`, `IndexConfig`, `FinetuneConfig`, `GenerationConfig`, `EvalConfig`) loaded from `config/base.yaml`, with per-mode overrides in `config/rag_only.yaml`, `finetune_only.yaml`, and `combined.yaml` that inherit the base and change only what differs. Verified paper/chunk/QA ID consistency across both branches, wrote down the data-flow map (raw papers → cleaned text → chunks → QA → RAG outputs / fine-tuning data), removed outdated experiment files, and made a status table (done / partial / pending).

**Structured RAG evaluation (`src/evaluation/`).** Built out the four metric families: `retrieval_metrics.py` (precision@k, recall@k, hit@k, MRR, nDCG), `generation_metrics.py` (BLEU, ROUGE, BERTScore, token-F1, exact match), `rag_metrics.py` (faithfulness, answer grounding rate, context utilization), and `efficiency_metrics.py` (latency, tokens/sec, RSS). Ran retrieval on a fixed question set across top-k values, logged chunks/scores/section metadata, and characterized the common failure modes — over-broad chunks, missing local context, and noisy semantic matches. Refined the RAG prompt toward grounded answers and compared grounded vs non-grounded generation, logging hallucination/incomplete cases. Added an out-of-domain guard: when the top retrieval score is below **0.30**, no context is injected and the model answers from its own knowledge, so off-topic questions aren't derailed by unrelated chunks.

**Comparison engine + fine-tuning prep (`src/demo_compare.py`).** Wrote `demo_compare.py` as the single shared engine the analysis notebooks call — it generates a base answer and a mode answer per gold question, scores both, and persists per-mode results. Noted (and handled) a quirk of the LoRA adapter: trained on passage-completion templates, it only answers cleanly when the **question leads and context follows**, so both retrieval modes use that ordering. Finalized the fine-tuning JSONL schema, confirmed the paper-level split separation, and ran a small data-loading dry run.

**First structured comparison + docs.** Created a shared evaluation set (summaries, methods, results, comparisons, reasoning), ran the RAG baseline against fine-tuning-format outputs, and compared factuality, grounding, completeness, relevance, fluency, and hallucination tendency. Early read: RAG is the strongest, grounded option; the fine-tuned adapter adds a clear domain register but, trained on self-supervised continuation/section data, doesn't yet beat the base model on overlap metrics. Updated the README with the two-track architecture and a diagram, and documented the preprocessing/chunking pipeline. Also kept the test suite green (hermetic pytest — the LLM client, the network, BERTScore, MLX, and FAISS are mocked).

## Next steps

- Expand docs for FAISS, the generation path, and the fine-tuning dataset format.
- Build report-ready tables for evaluation questions, outputs, and pipeline status.
- Save representative model outputs for the final report/presentation.
- Begin drafting the final report and presentation structure.
