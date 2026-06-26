# Weekly Report — Week 1 (May 16–17)

**Hours:** 23:10
**Focus:** hardening the ingestion → chunking → QA pipeline, standing up the first FAISS retrieval baseline, and wiring a minimal generation path so RAG and fine-tuning can be compared on the same data.

## Objectives

1. Review and clean the research-paper dataset pipeline.
2. Make the dataset structure serve both the RAG and fine-tuning tracks.
3. Build a first FAISS retrieval baseline.
4. Wire a minimal generation path and start framing the RAG-vs-fine-tuning comparison.

## Work completed

**Ingestion and chunking (`src/scraper/`, `src/indexing/chunker.py`).** Reviewed the full path from arXiv PDFs → cleaned text → chunks → QA pairs. `arxiv_scraper.py` pulls the PDFs into `data/papers/`; `pdf_parser.py` (PyMuPDF) extracts text and `text_cleaner.py` handles de-hyphenation, headers/footers, and LaTeX artifacts. Reworked the chunker to be sentence-aware with abbreviation guards (so "et al.", "e.g.", "i.e." don't trigger false splits), producing ~500-character chunks with 100-character overlap and a 100-character minimum. Each `TextChunk` carries a stable `chunk_id` of the form `source__section__index`, which gives the shared key linking paper → section → chunk → QA pair. Added a `_is_reference_chunk` heuristic to drop bibliography fragments (dense `[n]` markers / "et al." / arXiv ids) that survive two-column reconstruction. Saved a clean intermediate chunk set to `data/processed/papers_chunks.json`. Kept part of QA generation manual for quality control while starting to script the rest.

**First FAISS baseline (`src/indexing/faiss_store.py`, `src/rag/retriever.py`).** Chose `all-MiniLM-L6-v2` (384-dim, ~80 MB, fast on CPU/MPS) for embeddings and built `FaissStore` around a `IndexFlatIP` index with L2-normalized vectors, so inner product equals cosine similarity and scores stay in a familiar range. The store persists `index.faiss`, `chunks.json`, and `config.json` together under `faiss_indexes/papers/` so the position→chunk mapping can't drift. Wrote the retriever to map a question to its top-k `(chunk, score)` results with source/section metadata attached, tested it on sample questions, and compared top-k settings.

**Minimal generation path.** Stood up a minimal generation script and adapted the RAG prompt template to feed retrieved chunks in as context, checking latency and output formatting against a plain no-context call. (At this point generation went through an SGLang runtime — see Week 4 for why that later moved to Ollama.)

**Fine-tuning data format (`src/finetuning/data_prep.py`, `src/config.py`).** Defined the fine-tuning data format and compared instruction-response vs chat-style message layouts. Centralized the knobs in `FinetuneConfig` (base model, rank, layers, iterations, paths) inside the typed `src/config.py`. Created paper-level train/validation/test splits with a leakage check and a JSONL writer, plus a small sample for smoke testing.

**Evaluation scaffolding (`src/evaluation/`).** Sketched the four metric families the evaluator would own — retrieval, generation, RAG-grounding, and efficiency — and a shared question set, and drafted the manual rubric for factuality, relevance, and hallucination.

## Next steps

- Finish the retrieval → generation integration.
- Run more structured RAG-vs-fine-tuning baseline comparisons.
- Improve logging of retrieved evidence and generated answers.
- Expand documentation and lay out the next experiment stage.

*Note: the prior week's hours were reduced by moving/logistics and WiFi issues; I'm adding make-up hours over the weekend/Monday to stay on track.*
