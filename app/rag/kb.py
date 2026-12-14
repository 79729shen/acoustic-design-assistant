"""KnowledgeBase: load -> parse -> chunk -> index -> search."""
from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .chunker import Chunk, chunk_document
from .parsers import SUPPORTED_EXTENSIONS, Document, ParseError, parse_document
from .retrievers import (
    BM25,
    APIEmbedder,
    LSAEncoder,
    make_index,
    rank_desc,
    reciprocal_rank_fusion,
)
from .text import expand_query, tokenize

log = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Identifiers such as project codes / part numbers (letter first, contains a digit: x1, evt2, u07)
IDENT_RE = re.compile(r"[a-z][a-z0-9.]*[0-9][a-z0-9.]*")


def query_identifiers(query: str) -> set:
    return {t for t in tokenize(query) if IDENT_RE.fullmatch(t)}


class KnowledgeBase:
    def __init__(
        self,
        knowledge_dir: Path,
        upload_dir: Optional[Path] = None,
        chunking: str = "heading",
        max_chars: int = 600,
        dense: str = "lsa",               # "lsa" | "api" | "none"
        vector_backend: str = "numpy",    # "numpy" | "faiss"
        embedder: Optional[APIEmbedder] = None,
        use_synonyms: bool = True,
        rrf_k: int = 60,
    ):
        self.knowledge_dir = Path(knowledge_dir)
        self.upload_dir = Path(upload_dir) if upload_dir else None
        self.chunking, self.max_chars = chunking, max_chars
        self.dense_mode = dense if (dense != "api" or embedder is not None) else "lsa"
        self.vector_backend = vector_backend
        self.embedder = embedder
        self.use_synonyms = use_synonyms
        self.rrf_k = rrf_k
        self.documents: Dict[str, Document] = {}
        self.chunks: List[Chunk] = []
        self._lock = threading.Lock()
        self.build_seconds = 0.0
        self.warnings: List[str] = []
        self._load_all()
        self.build()

    # ------------------------------------------------------------------ load
    def _load_dir(self, folder: Path, uploaded: bool) -> None:
        if not folder or not folder.exists():
            return
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS or path.name.startswith("."):
                continue
            try:
                doc = parse_document(path.name, path.read_bytes(), uploaded=uploaded)
            except ParseError as exc:
                self.warnings.append(f"{path.name}: {exc}")
                continue
            if uploaded:  # keep the stored name as id so it is stable across restarts
                doc.doc_id = path.stem
            self.documents[doc.doc_id] = doc

    def _load_all(self) -> None:
        self._load_dir(self.knowledge_dir, uploaded=False)
        if self.upload_dir:
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            self._load_dir(self.upload_dir, uploaded=True)

    # ----------------------------------------------------------------- index
    def build(self) -> None:
        t0 = time.perf_counter()
        chunks: List[Chunk] = []
        for doc in self.documents.values():
            chunks.extend(chunk_document(doc, self.chunking, self.max_chars))
        tokens = [tokenize(c.index_text) for c in chunks]
        title_tokens = [set(tokenize(c.doc_title)) for c in chunks]
        bm25 = BM25(tokens)
        index, lsa = None, None
        dense_mode = self.dense_mode
        if chunks and dense_mode == "lsa":
            lsa = LSAEncoder()
            index = make_index(lsa.fit(tokens), self.vector_backend)
        elif chunks and dense_mode == "api":
            try:
                vecs = self.embedder.embed([c.index_text for c in chunks])
                index = make_index(vecs, self.vector_backend)
            except Exception as exc:  # network / auth problems -> graceful fallback
                self.warnings.append(f"Embedding API 失敗，改用 LSA：{exc}")
                log.warning("embedding API failed, falling back to LSA: %s", exc)
                dense_mode = "lsa"
                lsa = LSAEncoder()
                index = make_index(lsa.fit(tokens), self.vector_backend)
        with self._lock:
            self.chunks, self._tokens, self._bm25 = chunks, tokens, bm25
            self._title_tokens = title_tokens
            self._index, self._lsa, self._active_dense = index, lsa, dense_mode
        self.build_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- search
    def _dense_query(self, query: str, weighted) -> Optional[np.ndarray]:
        if self._index is None:
            return None
        if self._active_dense == "api":
            return self.embedder.embed([query])[0]
        return self._lsa.encode_query(weighted)

    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               use_synonyms: Optional[bool] = None, lexicon: Optional[Dict] = None) -> List[Dict]:
        use_syn = self.use_synonyms if use_synonyms is None else use_synonyms
        weighted = expand_query(query, use_syn, lexicon)
        with self._lock:
            chunks, bm25, index, titles = self.chunks, self._bm25, self._index, self._title_tokens
        if not chunks:
            return []
        n = len(chunks)
        bm_scores = bm25.scores(weighted)
        bm_rank = [i for i in rank_desc(bm_scores) if bm_scores[i] > 0]

        dense_rank: List[int] = []
        dense_scores: Dict[int, float] = {}
        if mode in ("hybrid", "dense") and index is not None:
            qv = self._dense_query(query, weighted)
            if qv is not None and np.any(qv):
                ids, sims = index.search(qv, n)
                dense_rank = ids
                dense_scores = dict(zip(ids, sims))

        bm_pos = {idx: r for r, idx in enumerate(bm_rank, start=1)}
        dn_pos = {idx: r for r, idx in enumerate(dense_rank, start=1)}
        if mode == "bm25" or (mode == "hybrid" and not dense_rank):
            order, fused = bm_rank, {}
        elif mode == "dense":
            order, fused = dense_rank, {}
        else:
            # Only fuse the top of each list so weak tails do not add noise.
            fused = reciprocal_rank_fusion({"bm25": bm_rank[:50], "dense": dense_rank[:50]}, self.rrf_k)
            order = sorted(fused, key=lambda i: (-fused[i], bm_pos.get(i, 10**9), i))

        # Identifier boost: when the query names a code that appears in a document
        # title (e.g. project "X1"), chunks of that document are ranked first.
        idents = query_identifiers(query)
        boosted = set()
        if idents:
            boosted = {i for i in order if titles[i] & idents}
            order = [i for i in order if i in boosted] + [i for i in order if i not in boosted]

        hits = []
        for rank, idx in enumerate(order[:k], start=1):
            c = chunks[idx]
            hits.append({
                "rank": rank,
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "section": c.section,
                "text": c.text,
                "score": round(fused.get(idx, bm_scores[idx] if mode != "dense" else dense_scores.get(idx, 0.0)), 6),
                "scores": {"bm25": round(bm_scores[idx], 4),
                           "dense": round(dense_scores[idx], 4) if idx in dense_scores else None,
                           "rrf": round(fused[idx], 6) if idx in fused else None},
                "ranks": {"bm25": bm_pos.get(idx), "dense": dn_pos.get(idx)},
                "boosted": idx in boosted,
            })
        return hits

    # ------------------------------------------------------------- documents
    def add_document(self, filename: str, data: bytes) -> Document:
        if len(data) > MAX_UPLOAD_BYTES:
            raise ParseError("檔案超過 10 MB 上限")
        doc = parse_document(filename, data, uploaded=True)
        if self.upload_dir:
            ext = Path(filename).suffix.lower()
            (self.upload_dir / f"{doc.doc_id}{ext}").write_bytes(data)
        self.documents[doc.doc_id] = doc
        self.build()
        return doc

    def remove_document(self, doc_id: str) -> bool:
        doc = self.documents.get(doc_id)
        if not doc or not doc.uploaded:
            return False
        if self.upload_dir:
            for p in self.upload_dir.glob(f"{doc_id}.*"):
                p.unlink(missing_ok=True)
        del self.documents[doc_id]
        self.build()
        return True

    def list_documents(self) -> List[Dict]:
        counts: Dict[str, int] = {}
        for c in self.chunks:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
        return [{"doc_id": d.doc_id, "title": d.title, "source": d.source, "kind": d.kind,
                 "uploaded": d.uploaded, "n_chunks": counts.get(d.doc_id, 0), "n_chars": len(d.markdown)}
                for d in self.documents.values()]

    def get_document(self, doc_id: str) -> Optional[Dict]:
        d = self.documents.get(doc_id)
        if not d:
            return None
        return {"doc_id": d.doc_id, "title": d.title, "source": d.source, "kind": d.kind,
                "uploaded": d.uploaded, "markdown": d.markdown,
                "chunks": [c.to_dict() for c in self.chunks if c.doc_id == doc_id]}

    def stats(self) -> Dict:
        return {"documents": len(self.documents), "chunks": len(self.chunks),
                "vocabulary": len(self._bm25.idf) if self.chunks else 0,
                "chunking": self.chunking, "max_chars": self.max_chars,
                "dense": self._active_dense, "vector_backend": self.vector_backend,
                "synonyms": self.use_synonyms, "build_ms": round(self.build_seconds * 1000, 1),
                "warnings": self.warnings}
