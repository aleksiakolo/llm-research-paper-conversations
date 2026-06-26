"""Text-cleaning helpers for raw PDF text."""

import re


def clean_text(text: str) -> str:
    # De-hyphenate line-break splits before collapsing whitespace, otherwise
    # the newline anchor is gone.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\S+@\S+\.\S+", "[email]", text)
    text = re.sub(r"http[s]?://\S+", "[url]", text)
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", text)
    return text


def is_mostly_printable(line: str, threshold: float = 0.8) -> bool:
    if not line:
        return True

    printable_count = 0
    for char in line:
        if char.isprintable():
            printable_count += 1

    return (printable_count / len(line)) >= threshold


def clean_blocks_text(text: str) -> str:
    kept_lines = []
    for line in text.split("\n"):
        stripped = line.strip()

        # Drop equation/figure noise that is mostly non-printable characters.
        if not is_mostly_printable(line):
            continue

        # Very short blocks are usually page furniture, not prose.
        if len(stripped) < 20:
            continue

        kept_lines.append(line)

    return clean_text("\n".join(kept_lines))
