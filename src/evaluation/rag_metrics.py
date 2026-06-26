"""Reference-free metrics for whether an answer is grounded in its context."""

import re


def _ngrams(tokens, n):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _split_sentences(text):
    parts = re.split(r"[.!?]", text)
    sentences = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def compute_faithfulness(answers, contexts) -> float:
    if not answers:
        return 0.0
    total = 0.0
    for answer, context in zip(answers, contexts, strict=False):
        total += _faithfulness_for_answer(answer, context)
    return total / len(answers)


def _faithfulness_for_answer(answer, context) -> float:
    context_lower = context.lower()
    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0

    faithful = 0
    for sentence in sentences:
        trigrams = _ngrams(sentence.lower().split(), 3)
        if _overlap_fraction(trigrams, context_lower) > 0.30:
            faithful += 1
    return faithful / len(sentences)


def compute_answer_grounding_rate(answers, contexts) -> float:
    if not answers:
        return 0.0
    grounded = 0
    for answer, context in zip(answers, contexts, strict=False):
        fourgrams = _ngrams(answer.lower().split(), 4)
        # Lenient threshold: only flag answers almost entirely invented vs context.
        if _overlap_fraction(fourgrams, context.lower()) > 0.10:
            grounded += 1
    return grounded / len(answers)


def compute_context_utilization(answers, contexts) -> float:
    """Mean fraction of retrieved chunks actually echoed in the answer."""
    if not answers:
        return 0.0
    total = 0.0
    for answer, chunks in zip(answers, contexts, strict=False):
        total += _utilization_for_answer(answer, chunks)
    return total / len(answers)


def _utilization_for_answer(answer, chunks) -> float:
    # Accept either a list of chunks or a single string.
    if isinstance(chunks, str):
        chunks = [chunks]
    if not chunks:
        return 0.0

    answer_words = set(answer.lower().split())
    used = 0
    for chunk in chunks:
        chunk_words = chunk.lower().split()
        if not chunk_words:
            continue
        overlap = sum(1 for w in chunk_words if w in answer_words)
        if overlap / len(chunk_words) > 0.15:
            used += 1
    return used / len(chunks)


def _overlap_fraction(ngrams, context_lower) -> float:
    if not ngrams:
        return 0.0
    present = 0
    for gram in ngrams:
        if " ".join(gram) in context_lower:
            present += 1
    return present / len(ngrams)
