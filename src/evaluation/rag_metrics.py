"""
src/evaluation/rag_metrics.py
=============================
Reference-free metrics that ask whether an answer is grounded in its context.

Why this exists:
    BLEU/ROUGE compare an answer to a gold reference, but in RAG the failure mode
    we care most about is hallucination: the model saying something the retrieved
    context does not support. These metrics need no reference — they compare the
    answer against the context the model was actually given:
      - faithfulness: do the answer's sentences echo the context (trigram overlap)?
      - grounding rate: is the answer as a whole anchored in context (4-gram overlap)?
      - context utilization: are the retrieved chunks actually being used?

    All three are deliberately cheap n-gram heuristics, not model-judged. They are
    a smoke alarm for ungrounded generation, not a precise truth oracle.
"""

import re


def _ngrams(tokens, n):
    """Return the list of n-grams (as tuples) from a token list."""
    # Fewer tokens than n means no n-grams exist; range handles that naturally.
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _split_sentences(text):
    """Split text into non-empty sentences on .!? punctuation."""
    parts = re.split(r"[.!?]", text)
    sentences = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def compute_faithfulness(answers, contexts) -> float:
    """Mean fraction of answer sentences whose trigrams overlap their context."""
    if not answers:
        return 0.0
    total = 0.0
    for answer, context in zip(answers, contexts, strict=False):
        total += _faithfulness_for_answer(answer, context)
    return total / len(answers)


def _faithfulness_for_answer(answer, context) -> float:
    """Fraction of an answer's sentences that are faithful to its context."""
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
    """Fraction of answers whose 4-grams sufficiently overlap their context."""
    if not answers:
        return 0.0
    grounded = 0
    for answer, context in zip(answers, contexts, strict=False):
        fourgrams = _ngrams(answer.lower().split(), 4)
        # A 10% threshold is intentionally lenient: we only flag answers that are
        # almost entirely invented relative to the context they were handed.
        if _overlap_fraction(fourgrams, context.lower()) > 0.10:
            grounded += 1
    return grounded / len(answers)


def compute_context_utilization(answers, contexts) -> float:
    """Mean fraction of retrieved chunks that are actually echoed in the answer.

    Each contexts element is the list of retrieved chunk texts for one answer; a
    bare string is tolerated and treated as a single chunk.
    """
    if not answers:
        return 0.0
    total = 0.0
    for answer, chunks in zip(answers, contexts, strict=False):
        total += _utilization_for_answer(answer, chunks)
    return total / len(answers)


def _utilization_for_answer(answer, chunks) -> float:
    """Fraction of one answer's retrieved chunks that were used in the answer."""
    # Normalize the two accepted shapes (list of chunks, or a single string) into
    # a list so the loop below is uniform.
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
        # A chunk counts as "used" if a meaningful slice of it surfaces in the
        # answer; 15% balances ignoring incidental stopword matches against
        # crediting genuinely-cited chunks.
        if overlap / len(chunk_words) > 0.15:
            used += 1
    return used / len(chunks)


def _overlap_fraction(ngrams, context_lower) -> float:
    """Fraction of the given n-grams whose joined text appears in the context."""
    if not ngrams:
        return 0.0
    present = 0
    for gram in ngrams:
        if " ".join(gram) in context_lower:
            present += 1
    return present / len(ngrams)
