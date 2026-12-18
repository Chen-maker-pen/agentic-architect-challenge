"""Small text utilities shared by the agents."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

STOPWORDS = frozenset("""
a an and are as at be but by can could do does for from had has have how i if in into is it
its me my of on or our so that the their them then there these they this to was we were what
when where which who why will with would you your yours
""".split())  # noqa: SIM905


def stem(token: str) -> str:
    """Tiny suffix stripper so "syncing"/"sync" and "invoices"/"invoice" match.
    Not linguistically perfect, but consistent, which is all retrieval needs."""
    for suffix in ("ing", "ed", "s"):
        if token.endswith(suffix) and not token.endswith("ss") and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token[:-1] if token.endswith("e") and len(token) > 4 else token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _WORD.findall(text.lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.strip()) if s.strip()]


def word_count(text: str) -> int:
    return len(text.split())


def estimate_tokens(text: str) -> int:
    """~4 characters per token for English. Good enough for budgeting; avoids a
    tokenizer dependency (trade-off documented in the README)."""
    return max(1, len(text) // 4)


def truncate_words(text: str, max_words: int) -> str:
    """Cut to ``max_words`` at a sentence boundary when possible."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    cut = " ".join(words[:max_words])
    last_stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_stop > len(cut) * 0.5:
        return cut[: last_stop + 1]
    return cut.rstrip(",;: ") + "…"
