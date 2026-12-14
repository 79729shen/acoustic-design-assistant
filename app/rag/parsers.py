"""Document parsing: Markdown / TXT / PDF / DOCX -> (title, markdown text).

Everything is converted to Markdown so a single heading-aware chunker can
handle all formats and citations can point to a section (or a PDF page).
"""
from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
from xml.etree import ElementTree as ET

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Document:
    doc_id: str
    title: str
    markdown: str
    source: str            # file name
    kind: str              # md / txt / pdf / docx
    uploaded: bool = False
    meta: Dict = field(default_factory=dict)


class ParseError(ValueError):
    pass


def decode_text(data: bytes) -> str:
    """UTF-8 first; fall back to Big5/CP950, which is still common in Taiwan."""
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _first_h1(markdown: str) -> Optional[str]:
    m = re.search(r"^#\s+(.+)$", markdown, flags=re.M)
    return m.group(1).strip() if m else None


def parse_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ParseError("解析 PDF 需要安裝 pypdf（pip install pypdf）") from exc
    reader = PdfReader(io.BytesIO(data))
    parts = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        # PDF lines are broken visually; re-join CJK text split across lines
        text = re.sub(r"(?<=[\u4e00-\u9fff，、（])[ \t]*\n[ \t]*(?=[\u4e00-\u9fff0-9A-Za-z（])", "", text)
        if text:
            parts.append(f"## 第 {i} 頁\n\n{text}")
    if not parts:
        raise ParseError("PDF 沒有可擷取的文字（可能是掃描影像，需要先 OCR）")
    return "\n\n".join(parts)


def _docx_styles(z: zipfile.ZipFile) -> Dict[str, str]:
    """styleId -> style name (heading styles have localized IDs, e.g. '1' in zh-TW Word)."""
    try:
        root = ET.fromstring(z.read("word/styles.xml"))
    except KeyError:
        return {}
    out = {}
    for st in root.iter(W_NS + "style"):
        sid = st.get(W_NS + "styleId")
        name = st.find(W_NS + "name")
        if sid and name is not None:
            out[sid] = (name.get(W_NS + "val") or "").lower()
    return out


def parse_docx(data: bytes) -> str:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        root = ET.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ParseError("無法解析 DOCX 檔案") from exc
    styles = _docx_styles(z)
    body = root.find(W_NS + "body")
    lines = []
    for el in list(body) if body is not None else []:
        if el.tag == W_NS + "p":
            text = "".join(t.text or "" for t in el.iter(W_NS + "t")).strip()
            if not text:
                continue
            level = None
            ps = el.find(f"{W_NS}pPr/{W_NS}pStyle")
            if ps is not None:
                name = styles.get(ps.get(W_NS + "val"), ps.get(W_NS + "val", "")).lower()
                m = re.match(r"heading\s*(\d)", name)
                if m:
                    level = min(int(m.group(1)), 6)        # Heading 1 -> "#"
                elif name == "title":
                    level = 1
            lines.append(("#" * level + " " + text) if level else text)
            lines.append("")
        elif el.tag == W_NS + "tbl":
            for row in el.iter(W_NS + "tr"):
                cells = ["".join(t.text or "" for t in c.iter(W_NS + "t")).strip()
                         for c in row.iter(W_NS + "tc")]
                lines.append(" | ".join(cells))
            lines.append("")
    text = "\n".join(lines).strip()
    if not text:
        raise ParseError("DOCX 沒有文字內容")
    return text


def make_doc_id(filename: str, data: bytes, uploaded: bool) -> str:
    stem = Path(filename).stem
    slug = re.sub(r"[^\w\-]+", "_", stem).strip("_")[:40] or "doc"
    if not uploaded:
        return slug
    return f"up_{slug}_{hashlib.sha1(data).hexdigest()[:8]}"


def parse_document(filename: str, data: bytes, uploaded: bool = False) -> Document:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ParseError(f"不支援的檔案類型：{ext}（支援 {', '.join(sorted(SUPPORTED_EXTENSIONS))}）")
    if ext in (".md", ".markdown", ".txt"):
        markdown = decode_text(data)
        kind = "md" if ext != ".txt" else "txt"
    elif ext == ".pdf":
        markdown, kind = parse_pdf(data), "pdf"
    else:
        markdown, kind = parse_docx(data), "docx"
    title = _first_h1(markdown)
    if not title and kind == "pdf":       # PDFs have no headings: use the first short line
        first = next((l.strip() for l in markdown.splitlines()[1:] if l.strip()), "")
        title = re.sub(r"\s+", " ", first)[:60] if 0 < len(first) <= 80 else None
    title = title or Path(filename).stem
    return Document(doc_id=make_doc_id(filename, data, uploaded), title=title, markdown=markdown,
                    source=Path(filename).name, kind=kind, uploaded=uploaded)
