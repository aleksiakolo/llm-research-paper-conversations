# Weekly Report — Week 4 (June 5–7)

**Hours:** 25:28
**Focus:** making the whole pipeline reproducible from the CLI, writing the documentation and the technical report, and resolving the inference-engine issue that had been blocking local runs.

## Objectives

1. Turn the evaluation work into README + report documentation with report-ready tables.
2. Make the comparison reproducible end to end from the CLI.
3. Draft the main technical report sections.
4. Move results into a final presentation (takeaways, limitations, future work).

## Work completed

**Inference engine: SGLang → Ollama.** While finalizing the local inference path I hit a blocking issue with **SGLang on the M3 dev machine**: SGLang's runtime is built around CUDA — its attention kernels (flashinfer/triton) have no Apple-Silicon/Metal build — so the server failed during model load and, when it did start, crashed on the first decode with a backend/kernel error instead of returning tokens. Rather than fight an unsupported platform, I switched local generation to **Ollama** (`ollama serve` → `llama3.2:3b` at `localhost:11434/v1`), which has the best M3 compatibility. Because both speak the **OpenAI-compatible `/v1`** protocol, the change was isolated to a base-URL swap behind `src/generation/llm_client.py` (`OllamaClient`); the RAG prompt assembly, retrieval, and the `MLXClient` adapter path were untouched. SGLang stays documented in `ARCHITECTURE.md` as the **production** serving target (structured generation, RadixAttention prefix caching, higher throughput) precisely because the swap is config-only — local uses Ollama, production points the same client at an SGLang `/v1` endpoint.

**Fine-tuning run completed (`models/finetuned_papers/`).** Ran the LoRA fine-tune via MLX on the 4-bit Llama 3.2 3B base — rank 8, 8 layers, learning rate 1e-4 — producing a ~14 MB adapter and a clean loss curve (validation ≈1.53). The fine-tuned and combined modes load it through `MLXClient` and fall back to the base model when no adapter is present.

**Reproducible CLI (`cli/`).** Finalized and tested the command-line workflow on a small sample: `scrape.py` (arXiv → `data/papers/`), `build_index.py` (chunk → embed → FAISS, native + LangChain-in-subprocess with the `OMP_NUM_THREADS=1` pin), `prepare_data.py` (chunks → JSONL), `finetune.py`, `plot_training.py`, `run_experiment.py` (writes `results/<mode>/evaluation.json` + a comparison roll-up), and `evaluate.py`. Verified the full path runs end to end.

**Documentation (`README.md`, `ARCHITECTURE.md`).** Rewrote the README around the RAG / fine-tuning / evaluation structure with setup, the data pipeline, FAISS + Ollama usage, the fine-tuning workflow, example commands, and limitations. `ARCHITECTURE.md` now carries the system diagram, the three answer modes (`rag`, `finetune`, `combined`), the data flow, and the local-vs-production (Ollama/SGLang) serving note.

**Technical report + tables.** Set up the LaTeX report and drafted the overview/motivation, dataset (47 papers → ≈6,100 chunks, preprocessing, chunking, QA), the RAG methodology (FAISS retrieval + generation), the fine-tuning data prep, and the evaluation setup. Added preliminary results, tables for dataset statistics / pipeline status / evaluation outputs, and representative RAG and fine-tuning examples. Wrote the limitations section: corpus size, self-supervised fine-tuning data (continuation/section-QA) being weak supervision for new facts, and the small held-out evaluation scope.

**Presentation.** Outlined the deck around problem → data → methods → results → limitations → next steps, with a slide for the two-track RAG-vs-fine-tuning architecture, the evaluation results and observed tradeoffs, and closing limitations/future-work/takeaways.

## Next steps

- Run a larger evaluation with stronger retrieval and a fuller fine-tuning pass (instruction-style QA pairs to lift the fine-tuned metrics).
- Clean citations, captions, formatting, and section transitions in the report.
- Finalize the slides from the report.
- Review README, CLI docs, report, and presentation for consistency, then package the final deliverables.
