# Weekly Report — Week 2 (May 23–24)

**Hours:** 24:11
**Focus:** a first end-to-end RAG baseline over the paper corpus and a working fine-tuning branch, plus the evaluation setup to compare the two.

## Objectives

1. Build the first end-to-end RAG baseline for research-paper QA.
2. Connect FAISS retrieval to generation.
3. Prepare the fine-tuning branch and a clean evaluation setup.
4. Run first baseline comparisons and note early tradeoffs.

## Work completed

**End-to-end RAG (`faiss_store.py`, `retriever.py`, `rag/chain.py`).** Finalized the chunk set (≈6,100 chunks from 47 papers), embedded it with `all-MiniLM-L6-v2`, and built the native FAISS index plus a LangChain index for the chain path. The LangChain index is built in a **separate subprocess** with `OMP_NUM_THREADS=1` pinned — faiss-cpu and torch each ship their own OpenMP runtime and holding two faiss contexts in one interpreter segfaults on macOS, so isolating the build was the load-bearing fix. Retrieval returns `(chunk, score)` with source-paper and section metadata; tested across top-k values and logged early weaknesses (noisy matches, chunks that don't carry enough answer evidence).

**Retrieval → generation pipeline.** Built the RAG prompt that injects the retrieved passages as numbered context, generated the first sample answers, and saved the retrieved evidence next to each response. Compared answers **with vs without** retrieved context to confirm the grounding gain, logged early hallucination / missing-evidence cases, and saved the first complete RAG baseline output. (Generation still ran through SGLang this week.)

**Fine-tuning dataset (`src/finetuning/data_prep.py`).** Implemented the two example types the adapter trains on: passage **continuation** (a 70/30 split of each chunk, "Continue this research passage: …") and **section Q&A** ("What is discussed in the {section}?" → "In the {section}, the paper discusses: …"). Added source-grounding so examples stay tied to paper text, filtered weak/vague/repetitive/unsupported items, and produced paper-level train/validation/test splits with a leakage check, written to JSONL — **10,647 train / 1,183 validation** examples in the current build.

**Fine-tuning pilot (`src/finetuning/train_mlx.py`, `src/generation/mlx_client.py`).** Selected `mlx-community/Llama-3.2-3B-Instruct-4bit` as the base and wrote the pilot config + tokenizer/model loading. Validated the JSONL loads, ran a small dry run, debugged formatting/tokenization, and compared sample outputs against the original QA references. `MLXClient` is the serving wrapper that loads the base + LoRA adapter.

**Evaluation setup (`src/evaluation/`).** Defined a held-out-paper question set and implemented the first metrics across `retrieval_metrics.py` (hit@k, evidence relevance), `generation_metrics.py`, and `rag_metrics.py` (grounding), plus the manual hallucination/relevance rubric. Ran early comparison outputs and summarized the first RAG-vs-fine-tuning differences.

## Next steps

- Split the project cleanly into RAG, fine-tuning, and evaluation components.
- Formalize pipeline status and remaining work.
- Strengthen evaluation logging and produce report-ready examples.
- Start moving results toward documentation and final deliverables.
