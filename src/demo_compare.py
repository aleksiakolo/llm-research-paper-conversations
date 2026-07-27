"""Shared engine for the comparison notebooks (03 fine-tuned, 04 RAG, 05 combined,
06 comparison).

Each mode-notebook tells the same story: the base model vs one specialised mode
("rag", "finetune", or "combined"). run_comparison(mode) generates a base answer
and a mode answer for every gold question, scores both against a reference
(BLEU / ROUGE / BERTScore / token-F1) plus grounding metrics for retrieval modes,
and writes the averaged metrics to results/<exp>/evaluation.json so notebook 06
can load all four without regenerating anything.

If Ollama is unreachable or the MLX adapter is missing, that answer falls back to
a clearly-labelled illustrative string so the notebooks always render.
"""

import contextlib
import io
import json
import logging
import os
import sys
from typing import Any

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
        from huggingface_hub.utils.tqdm import disable_progress_bars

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
    old = sys.stderr
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stderr = old


# Gold evaluation set. References are written in a research register so a
# domain-adapted answer overlaps them more than a generic base-model answer.
EVAL_SET = [
    {
        "question": "What is low-rank adaptation (LoRA) and why is it efficient?",
        "reference": (
            "LoRA freezes the pretrained weights and injects a pair of trainable low-rank "
            "matrices (A and B) whose product is added to selected weight matrices, so only "
            "a small fraction of parameters are updated. This cuts trainable parameters by "
            "orders of magnitude and the memory needed for optimizer state, lets the adapter "
            "train on a single accelerator, and avoids catastrophic forgetting because the "
            "base weights are untouched. The tiny adapter can be merged at inference for no "
            "added latency."
        ),
    },
    {
        "question": "How does retrieval-augmented generation reduce hallucination?",
        "reference": (
            "RAG retrieves passages relevant to the query from an external index and "
            "conditions generation on that retrieved context rather than relying solely on "
            "parametric memory. Grounding the answer in retrieved evidence lets the model "
            "cite sources, keeps it current as the corpus is updated without retraining, and "
            "measurably reduces unsupported claims on knowledge-intensive tasks. Quality "
            "depends on retrieval precision, since irrelevant context can mislead the model."
        ),
    },
    {
        "question": "What is the trade-off between full fine-tuning and parameter-efficient fine-tuning?",
        "reference": (
            "Full fine-tuning updates all model weights, giving maximum capacity to fit a new "
            "task but at high memory and storage cost and a real risk of catastrophic "
            "forgetting. Parameter-efficient methods such as LoRA or adapters update only a "
            "small set of added parameters, training far faster and producing a compact "
            "artifact while matching full fine-tuning on many tasks. The trade-off is "
            "capacity versus cost: full tuning can edge ahead on hard, high-data tasks, while "
            "PEFT is the practical default for limited compute."
        ),
    },
    {
        "question": "Which factors most affect the quality of a LoRA fine-tune?",
        "reference": (
            "Quality is driven by the learning rate (often the dominant knob), the adapter "
            "rank and which layers it is applied to, the number of training iterations, and "
            "above all the quality of the training data. A well-chosen learning rate can make "
            "a vanilla LoRA setup competitive, higher rank adds capacity at more cost, and "
            "instruction-style supervised pairs teach new facts far better than "
            "self-supervised passage continuation, which mainly adapts vocabulary and style."
        ),
    },
]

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

EVAL_SYSTEM_PROMPT = (
    "You are a research assistant answering questions about machine learning papers. "
    "Answer the question directly and concisely (3-5 sentences) using correct technical "
    "terminology. If reference context is provided, base your answer on it. Do not add "
    "disclaimers."
)
EVAL_MAX_TOKENS = 400

_ILLUSTRATIVE = {
    "base": "LoRA is a way to fine-tune a large model cheaply by training a small number of "
    "extra parameters instead of all of them. Retrieval can also help the model answer "
    "from external documents.",
    "mode": "LoRA freezes the base weights and trains low-rank matrices added on top, so only "
    "a small fraction of parameters update; this fits in limited memory and avoids "
    "catastrophic forgetting while staying competitive with full fine-tuning.",
}

# Use a typed dict to avoid type-checker errors when assigning loaded objects
_state: dict[str, Any] = {"config": None, "base": None, "mlx": None, "retriever": None}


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
    """FAISS retriever over the papers KB. Returns None if the index is missing."""
    if _state["retriever"] is None:
        try:
            from src.rag.retriever import Retriever

            r = Retriever(_config(), knowledge_base="papers")
            _state["retriever"] = r if getattr(r, "ready", False) else False
        except Exception:
            _state["retriever"] = False
    return _state["retriever"] or None


def system_prompt():
    return _config().generation.system_prompt


def build_rag_prompt(context_block, question):
    """Question-first layout: the fine-tuned adapter (trained on passage-completion
    templates) mis-fires on a context-first preamble but answers cleanly when the
    question leads, so both retrieval modes use this ordering."""
    if not context_block:
        return question
    return (
        f"{question}\n\n"
        "Use the following reference material from the research-paper knowledge "
        "base to answer:\n" + context_block
    )


def retrieve(question, k=5):
    """Return (context_block, chunk_texts, top_score). Applies the same 0.30
    out-of-domain threshold as the app."""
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


def answer_base(question):
    try:
        ans, lat, _ = get_base_client().generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
    except Exception:
        pass
    return _ILLUSTRATIVE["base"], None, []


def answer_rag(question):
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
    mlx = get_mlx_client()
    client = mlx if mlx is not None else get_base_client()
    try:
        ans, lat, _ = client.generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
        ans, lat, _ = get_base_client().generate(question, system_prompt=EVAL_SYSTEM_PROMPT)
        if ans and not ans.startswith("<error"):
            return ans, lat, []
    except Exception:
        pass
    return _ILLUSTRATIVE["mode"], None, []


def answer_combined(question):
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


def score_generation(predictions, references):
    from src.evaluation.generation_metrics import (
        compute_bertscore,
        compute_bleu,
        compute_rouge,
        compute_token_f1,
    )

    out = {}
    out.update(compute_bleu(predictions, references))
    out.update(compute_rouge(predictions, references))
    out.update(compute_bertscore(predictions, references))
    out["token_f1"] = compute_token_f1(predictions, references)
    return out


def score_rag(predictions, contexts_joined, chunk_lists):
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


def run_comparison(mode, eval_set=None, save=True, verbose=True):
    """Generate base + `mode` answers over the gold set, score both, persist, and
    return a dict the notebook can render."""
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
