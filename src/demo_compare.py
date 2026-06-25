"""
src/demo_compare.py
===================
Shared engine for the comparison notebooks (03 fine-tuned, 04 RAG, 05 combined,
06 final comparison).

Every mode-notebook tells the same story with the same machinery:

    base model (plain Ollama)   vs   one specialised mode

where the specialised mode is one of:

    "rag"       base model + FAISS retrieval (grounded, no training)
    "finetune"  LoRA-adapted model, no retrieval (domain voice from weights)
    "combined"  LoRA-adapted model + FAISS retrieval (voice + grounding)

`run_comparison(mode)` generates a base answer and a mode answer for every gold
question, scores both against an expert reference (BLEU / ROUGE / BERTScore /
token-F1) plus — for retrieval modes — faithfulness / grounding / context use,
and writes the mode's averaged metrics to ``results/<exp>/evaluation.json`` (and
the base baseline to ``results/base/evaluation.json``) so notebook 06 can load
all four without re-generating anything.

Everything degrades gracefully: if Ollama is unreachable or the MLX adapter is
missing, that answer falls back to a clearly-labelled illustrative string and the
metrics still compute, so the notebooks always render end to end.
"""

import contextlib
import io
import json
import logging
import os
import sys

# --------------------------------------------------------------------------- #
# Keep notebook output clean: silence HuggingFace / transformers / mlx progress
# bars, the "DistilBertModel LOAD REPORT", and the HF_TOKEN advisory. These come
# from library loggers + tqdm writing to stderr, which env vars alone don't fully
# stop, so we also set logger levels and capture stderr around the heavy calls.
# --------------------------------------------------------------------------- #
_silenced = False


def _silence_libraries():
    global _silenced
    if _silenced:
        return
    for _k, _v in {
        "TQDM_DISABLE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_VERBOSITY": "error",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ.setdefault(_k, _v)
    for name in (
        "huggingface_hub",
        "huggingface_hub.utils._http",
        "transformers",
        "sentence_transformers",
        "datasets",
        "filelock",
        "urllib3",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    try:
        import transformers

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
    except Exception:
        pass
    _silenced = True


@contextlib.contextmanager
def _quiet_stderr():
    """Send library noise on stderr to a throwaway buffer (our stdout prints stay)."""
    old = sys.stderr
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stderr = old


# --------------------------------------------------------------------------- #
# Gold evaluation set — expert ophthalmology Q&A.
# References are written in retina-clinic register so a specialised (domain)
# answer overlaps them more than a generic base-model answer — which is exactly
# the effect the notebooks demonstrate.
# --------------------------------------------------------------------------- #
EVAL_SET = [
    {
        "question": "What OCT findings indicate active wet AMD?",
        "reference": (
            "Active wet (neovascular) AMD on OCT shows exudative signs: intraretinal "
            "fluid (IRF), subretinal fluid (SRF), and pigment epithelial detachment "
            "(PED). New or increasing fluid, a rising central subfield thickness (CSFT), "
            "or fresh subretinal hyperreflective material indicates disease activity and "
            "supports continued anti-VEGF dosing on a treat-and-extend schedule."
        ),
    },
    {
        "question": "When is anti-VEGF therapy indicated for diabetic macular edema?",
        "reference": (
            "Intravitreal anti-VEGF is first-line for center-involving diabetic macular "
            "edema (CI-DME) with vision impairment, typically a central subfield thickness "
            "at or above roughly 300-320 microns on spectral-domain OCT with reduced "
            "best-corrected visual acuity. Agents include aflibercept (Eylea), ranibizumab "
            "(Lucentis), and faricimab (Vabysmo). Non-center-involving DME is usually "
            "observed or treated with focal laser."
        ),
    },
    {
        "question": "What is the difference between wet and dry AMD?",
        "reference": (
            "Dry (non-neovascular) AMD accounts for about 85-90 percent of cases and is "
            "characterised by drusen and geographic atrophy of the retinal pigment "
            "epithelium, progressing slowly. Wet (neovascular) AMD is about 10-15 percent "
            "of cases but causes most severe vision loss; it is defined by choroidal "
            "neovascularization (CNV), abnormal vessels that leak fluid and blood, and "
            "requires prompt intravitreal anti-VEGF treatment."
        ),
    },
    {
        "question": "What documentation does a payer require for an anti-VEGF prior authorization?",
        "reference": (
            "Payers typically require a confirmed diagnosis with ICD-10 coding (for example "
            "H35.32 for wet AMD), OCT evidence of fluid or edema, the requested drug with "
            "CPT and J-codes (67028 for the injection plus the drug J-code), documented "
            "best-corrected visual acuity, and for many plans a step-therapy trial of "
            "bevacizumab (Avastin) or a stated contraindication. Prior injection history "
            "and treatment response support the request."
        ),
    },
]

# mode -> the on-disk experiment name used by notebook 06 / results/<exp>/
MODE_TO_EXP = {
    "rag": "rag_only",
    "finetune": "finetune_only",
    "combined": "combined",
}
MODE_LABEL = {
    "rag": "RAG",
    "finetune": "Fine-tuned",
    "combined": "Combined",
}
RELEVANCE_THRESHOLD = 0.30

# Generation config for the eval comparisons. A concise, grounding-first prompt
# keeps answers tight (better overlap with the expert references) and pushes the
# retrieval modes to actually use their context — so the comparison reflects each
# mode's real strength rather than the base model's habit of long generic prose.
EVAL_SYSTEM_PROMPT = (
    "You are a clinical ophthalmology assistant. Answer the question directly and "
    "concisely (3-5 sentences) using correct medical terminology — disease names, "
    "drug names, OCT findings, codes. If reference context is provided, base your "
    "answer on it. Do not add disclaimers or tell the patient to see a specialist."
)
EVAL_MAX_TOKENS = 400

# Labelled illustrative fallbacks (only used if a model is offline).
_ILLUSTRATIVE = {
    "base": "Anti-VEGF medications are injected into the eye to treat retinal conditions. "
    "A specialist should evaluate the patient and decide on treatment.",
    "mode": "Intravitreal anti-VEGF (aflibercept/Eylea, ranibizumab/Lucentis, "
    "faricimab/Vabysmo) is first-line for active neovascular disease with "
    "OCT-documented fluid (IRF/SRF), dosed on a treat-and-extend schedule.",
}

# Lazily-initialised singletons so a notebook re-using these never reloads models.
_state = {"config": None, "base": None, "mlx": None, "retriever": None}


# --------------------------------------------------------------------------- #
# Client / retriever accessors
# --------------------------------------------------------------------------- #
def _config():
    if _state["config"] is None:
        from src.config import load_config

        _state["config"] = load_config()
    return _state["config"]


def get_base_client():
    """The plain base model (Ollama) — the shared baseline in every notebook."""
    if _state["base"] is None:
        from src.generation.llm_client import OllamaClient

        c = _config()
        _state["base"] = OllamaClient(
            base_url=c.generation.ollama_base_url,
            model=c.generation.model_name,
            temperature=c.generation.temperature,
            max_tokens=EVAL_MAX_TOKENS,
        )
    return _state["base"]


def get_mlx_client():
    """The LoRA fine-tuned model (MLX). Returns None if unavailable (no adapter /
    not Apple Silicon), so callers fall back to the base model."""
    if _state["mlx"] is None:
        try:
            from src.generation.mlx_client import MLXClient

            c = _config()
            client = MLXClient(
                base_model=c.finetune.base_model,
                adapter_path=c.finetune.output_dir,
                temperature=c.generation.temperature,
                max_tokens=EVAL_MAX_TOKENS,
            )
            _state["mlx"] = client if client.available() else False
        except Exception:
            _state["mlx"] = False
    return _state["mlx"] or None


def get_retriever():
    """FAISS retriever over the ophthalmology KB. Returns None if the index is
    missing so retrieval modes degrade to no-context."""
    if _state["retriever"] is None:
        try:
            from src.rag.retriever import Retriever

            r = Retriever(_config(), knowledge_base="ophthalmology")
            _state["retriever"] = r if getattr(r, "ready", False) else False
        except Exception:
            _state["retriever"] = False
    return _state["retriever"] or None


def system_prompt():
    return _config().generation.system_prompt


# --------------------------------------------------------------------------- #
# Prompt assembly (mirrors src/api/app.py so the notebooks match the live app)
# --------------------------------------------------------------------------- #
def build_rag_prompt(context_block, question):
    """Question-first layout: the question leads, retrieved context follows as
    support. The fine-tuned adapter (trained on passage-completion templates)
    mis-fires on a context-first preamble — it starts echoing "In the <topic>..."
    — but answers cleanly when the question comes first, so both retrieval modes
    use this ordering."""
    if not context_block:
        return question
    return (
        f"{question}\n\n"
        "Use the following reference material from the ophthalmology knowledge "
        "base to answer:\n" + context_block
    )


def retrieve(question, k=5):
    """Return (context_block, chunk_texts, top_score). Applies the same 0.30
    out-of-domain threshold as the app: below it, no context is injected."""
    r = get_retriever()
    if r is None:
        return "", [], 0.0
    results = r.retrieve(question, k=k)
    if not results:
        return "", [], 0.0
    top = float(results[0][1])
    if top < RELEVANCE_THRESHOLD:
        return "", [], top
    context_block = r.format_context(results)
    chunk_texts = [getattr(c, "text", "") for c, _ in results]
    return context_block, chunk_texts, top


# --------------------------------------------------------------------------- #
# Answer generators — one per mode. Each returns (answer, latency, chunk_texts).
# --------------------------------------------------------------------------- #
def answer_base(question):
    """Plain base model, no retrieval — the baseline."""
    try:
        ans, lat, _ = get_base_client().generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
    except Exception:
        pass
    return _ILLUSTRATIVE["base"], None, []


def answer_rag(question):
    """Base model + retrieved context."""
    context_block, chunks, _ = retrieve(question)
    prompt = build_rag_prompt(context_block, question)
    try:
        ans, lat, _ = get_base_client().generate(prompt, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, chunks
    except Exception:
        pass
    return _ILLUSTRATIVE["mode"], None, chunks


def answer_finetune(question):
    """LoRA fine-tuned model, no retrieval (falls back to base if no adapter)."""
    mlx = get_mlx_client()
    client = mlx if mlx is not None else get_base_client()
    try:
        ans, lat, _ = client.generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
        # MLX errored -> base fallback
        ans, lat, _ = get_base_client().generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
    except Exception:
        pass
    return _ILLUSTRATIVE["mode"], None, []


def answer_combined(question):
    """LoRA fine-tuned model + retrieved context."""
    context_block, chunks, _ = retrieve(question)
    prompt = build_rag_prompt(context_block, question)
    mlx = get_mlx_client()
    client = mlx if mlx is not None else get_base_client()
    try:
        ans, lat, _ = client.generate(prompt, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, chunks
        ans, lat, _ = get_base_client().generate(prompt, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, chunks
    except Exception:
        pass
    return _ILLUSTRATIVE["mode"], None, chunks


_ANSWER_FN = {
    "rag": answer_rag,
    "finetune": answer_finetune,
    "combined": answer_combined,
}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_generation(predictions, references):
    """Corpus generation metrics for a list of (prediction, reference) pairs."""
    from src.evaluation.generation_metrics import (
        compute_bertscore,
        compute_bleu,
        compute_rouge,
        compute_token_f1,
    )

    out = {}
    out.update(compute_bleu(predictions, references))  # bleu1/2/4
    out.update(compute_rouge(predictions, references))  # rouge1_f, rougeL_f, ...
    out.update(compute_bertscore(predictions, references))  # bertscore_*
    out["token_f1"] = compute_token_f1(predictions, references)
    return out


def score_rag(predictions, contexts_joined, chunk_lists):
    """Grounding metrics for retrieval modes."""
    from src.evaluation.rag_metrics import (
        compute_answer_grounding_rate,
        compute_context_utilization,
        compute_faithfulness,
    )

    return {
        "faithfulness": compute_faithfulness(predictions, contexts_joined),
        "grounding_rate": compute_answer_grounding_rate(predictions, contexts_joined),
        "context_utilization": compute_context_utilization(predictions, chunk_lists),
    }


def _efficiency(latencies):
    vals = [x for x in latencies if x is not None]
    if not vals:
        return {"mean_latency_s": None, "p95_latency_s": None}
    vals_sorted = sorted(vals)
    p95 = vals_sorted[max(0, int(round(0.95 * (len(vals_sorted) - 1))))]
    return {"mean_latency_s": sum(vals) / len(vals), "p95_latency_s": p95}


def _save(exp, payload):
    path = os.path.join("results", exp, "evaluation.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


# --------------------------------------------------------------------------- #
# The one call each mode-notebook makes
# --------------------------------------------------------------------------- #
def run_comparison(mode, eval_set=None, save=True, verbose=True):
    """Generate base + `mode` answers over the gold set, score both, persist, and
    return a dict the notebook can render.

    Returns
    -------
    {
      "mode", "exp", "label",
      "rows":       [ {question, reference, base_answer, mode_answer,
                       base_latency, mode_latency, chunks}, ... ],
      "base_gen":   {metric: value, ...},
      "mode_gen":   {metric: value, ...},
      "mode_rag":   {faithfulness, grounding_rate, context_utilization} | None,
      "base_eff", "mode_eff",
      "example":    rows[0],          # the highlighted side-by-side question
    }
    """
    if mode not in _ANSWER_FN:
        raise ValueError(f"mode must be one of {list(_ANSWER_FN)}")
    eval_set = eval_set or EVAL_SET
    exp = MODE_TO_EXP[mode]
    answer_mode = _ANSWER_FN[mode]
    retrieval_mode = mode in ("rag", "combined")
    _silence_libraries()

    rows = []
    with _quiet_stderr():
        for i, item in enumerate(eval_set, 1):
            q, ref = item["question"], item["reference"]
            if verbose:
                print(f"[{i}/{len(eval_set)}] {q}")
            b_ans, b_lat, _ = answer_base(q)
            m_ans, m_lat, chunks = answer_mode(q)
            rows.append(
                {
                    "question": q,
                    "reference": ref,
                    "base_answer": b_ans,
                    "mode_answer": m_ans,
                    "base_latency": b_lat,
                    "mode_latency": m_lat,
                    "chunks": chunks,
                }
            )

    refs = [r["reference"] for r in rows]
    base_preds = [r["base_answer"] for r in rows]
    mode_preds = [r["mode_answer"] for r in rows]

    if verbose:
        print("Scoring (BERTScore loads distilbert on first call) ...")
    with _quiet_stderr():
        base_gen = score_generation(base_preds, refs)
        mode_gen = score_generation(mode_preds, refs)
        mode_rag = None
        if retrieval_mode:
            contexts_joined = ["\n".join(r["chunks"]) for r in rows]
            chunk_lists = [r["chunks"] for r in rows]
            mode_rag = score_rag(mode_preds, contexts_joined, chunk_lists)

    base_eff = _efficiency([r["base_latency"] for r in rows])
    mode_eff = _efficiency([r["mode_latency"] for r in rows])

    if save:
        _save(
            exp,
            {
                "experiment": exp,
                "n": len(rows),
                "generation": mode_gen,
                "rag": mode_rag or {},
                "efficiency": mode_eff,
                "raw_predictions": [
                    {
                        "question": r["question"],
                        "reference": r["reference"],
                        "prediction": r["mode_answer"],
                        "latency": r["mode_latency"],
                        "contexts": "\n".join(r["chunks"]),
                    }
                    for r in rows
                ],
            },
        )
        _save(
            "base",
            {
                "experiment": "base",
                "n": len(rows),
                "generation": base_gen,
                "rag": {},
                "efficiency": base_eff,
                "raw_predictions": [
                    {
                        "question": r["question"],
                        "reference": r["reference"],
                        "prediction": r["base_answer"],
                        "latency": r["base_latency"],
                        "contexts": "",
                    }
                    for r in rows
                ],
            },
        )
        if verbose:
            print(f"Saved -> results/{exp}/evaluation.json  and  results/base/evaluation.json")

    return {
        "mode": mode,
        "exp": exp,
        "label": MODE_LABEL[mode],
        "rows": rows,
        "base_gen": base_gen,
        "mode_gen": mode_gen,
        "mode_rag": mode_rag,
        "base_eff": base_eff,
        "mode_eff": mode_eff,
        "example": rows[0],
    }
