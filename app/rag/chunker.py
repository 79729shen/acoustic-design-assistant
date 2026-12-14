"""Chunking strategies.

* heading  – split on Markdown headings, keep the heading path as context,
             pack paragraphs up to `max_chars` (default, used in production)
* fixed    – sliding character window that ignores structure (baseline for
             the retrieval experiments in eval/run_eval.py)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Dict, List

from .parsers import Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    order: int

    @property
    def index_text(self) -> str:
        """Text used for indexing: the heading path adds context words."""
        return f"{self.doc_title} {self.section}\n{self.text}"

    def to_dict(self) -> Dict:
        return asdict(self)


def _split_long(paragraph: str, max_chars: int) -> List[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: List[str] = []
    units = paragraph.split("\n") if "\n" in paragraph else SENT_SPLIT_RE.split(paragraph)
    buf = ""
    for u in units:
        if not u:
            continue
        sep = "\n" if "\n" in paragraph else ""
        cand = (buf + sep + u) if buf else u
        if len(cand) > max_chars and buf:
            pieces.append(buf)
            buf = u
        else:
            buf = cand
    if buf:
        pieces.append(buf)
    # a single unit may still be too long -> hard wrap
    out: List[str] = []
    for p in pieces:
        while len(p) > max_chars:
            out.append(p[:max_chars])
            p = p[max_chars:]
        if p:
            out.append(p)
    return out


def chunk_heading(doc: Document, max_chars: int = 600) -> List[Chunk]:
    chunks: List[Chunk] = []
    path: List[tuple] = []
    lines: List[str] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        lines.clear()
        if not body:
            return
        section = " > ".join(h for _, h in path) or "概要"
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        buf = ""
        for para in paragraphs:
            for piece in _split_long(para, max_chars):
                cand = (buf + "\n\n" + piece) if buf else piece
                if len(cand) > max_chars and buf:
                    chunks.append(_mk(doc, section, buf, len(chunks)))
                    buf = piece
                else:
                    buf = cand
        if buf:
            chunks.append(_mk(doc, section, buf, len(chunks)))

    seen_title = False
    for line in doc.markdown.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and not seen_title and text == doc.title:
                seen_title = True        # the document title itself is not a section
                path = []
                continue
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, text))
            continue
        lines.append(line)
    flush()
    return chunks


def chunk_fixed(doc: Document, size: int = 300, overlap: int = 50) -> List[Chunk]:
    text = "\n".join(l for l in doc.markdown.splitlines() if not HEADING_RE.match(l))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks: List[Chunk] = []
    step = max(1, size - overlap)
    for start in range(0, max(1, len(text)), step):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(_mk(doc, f"字元 {start}–{start + len(piece)}", piece, len(chunks)))
        if start + size >= len(text):
            break
    return chunks


def _mk(doc: Document, section: str, text: str, order: int) -> Chunk:
    return Chunk(chunk_id=f"{doc.doc_id}#{order}", doc_id=doc.doc_id, doc_title=doc.title,
                 section=section, text=text, order=order)


def chunk_document(doc: Document, strategy: str = "heading", max_chars: int = 600) -> List[Chunk]:
    if strategy == "fixed":
        return chunk_fixed(doc, size=max_chars // 2, overlap=max_chars // 12)
    return chunk_heading(doc, max_chars=max_chars)
