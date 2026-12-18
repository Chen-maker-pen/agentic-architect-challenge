"""Document loading, chunking and BM25 retrieval.

Trade-off: BM25 (keyword) retrieval instead of vector embeddings. For a small,
domain-specific knowledge base it is fast, deterministic, explainable (you can
see which words matched), needs no embedding API calls and no vector DB. The
``Retriever`` interface would let a hybrid (BM25 + embeddings) retriever drop in
when the KB grows or queries get more paraphrased.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .text import tokenize


@dataclass(frozen=True)
class Chunk:
    id: str          # stable id used for citations, e.g. "refund_policy#2"
    source: str      # file name
    title: str       # nearest heading
    text: str


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    matched: list[str] = field(default_factory=list)


def load_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8")


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def chunk_document(text: str, source: str, max_chars: int = 900) -> list[Chunk]:
    """Split on markdown headings, then pack paragraphs up to ``max_chars``.
    Each chunk keeps its heading so it makes sense on its own."""
    stem = Path(source).stem
    sections: list[tuple[str, list[str]]] = []
    title, paras, buf = stem.replace("_", " ").title(), [], []

    def flush_para() -> None:
        if buf:
            paras.append(" ".join(buf).strip())
            buf.clear()

    for line in text.splitlines():
        m = _HEADING.match(line.strip())
        if m:
            flush_para()
            if paras:
                sections.append((title, paras))
            title, paras = m.group(2).strip(), []
        elif not line.strip():
            flush_para()
        else:
            buf.append(line.strip())
    flush_para()
    if paras:
        sections.append((title, paras))

    chunks: list[Chunk] = []
    for sec_title, sec_paras in sections:
        cur = ""
        for p in sec_paras:
            if cur and len(cur) + len(p) > max_chars:
                chunks.append(Chunk(f"{stem}#{len(chunks) + 1}", source, sec_title, cur.strip()))
                cur = ""
            cur += p + "\n"
        if cur.strip():
            chunks.append(Chunk(f"{stem}#{len(chunks) + 1}", source, sec_title, cur.strip()))
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._docs = [Counter(tokenize(f"{c.title} {c.text}")) for c in chunks]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / len(self._lens)
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_paths(cls, paths: list[Path], max_chars: int = 900) -> BM25Retriever:
        chunks: list[Chunk] = []
        for p in sorted(paths):
            chunks.extend(chunk_document(load_document(p), p.name, max_chars))
        return cls(chunks)

    def search(self, query: str, k: int = 4, min_score: float = 0.0) -> list[ScoredChunk]:
        q = set(tokenize(query))
        results: list[ScoredChunk] = []
        for chunk, doc, length in zip(self.chunks, self._docs, self._lens, strict=True):
            score, matched = 0.0, []
            for t in q:
                tf = doc.get(t, 0)
                if not tf:
                    continue
                matched.append(t)
                denom = tf + self.k1 * (1 - self.b + self.b * length / self._avg)
                score += self._idf.get(t, 0.0) * tf * (self.k1 + 1) / denom
            if score > min_score:
                results.append(ScoredChunk(chunk, round(score, 3), sorted(matched)))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]
