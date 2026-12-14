"""Retrievers: BM25 (sparse), LSA / API embeddings (dense), RRF fusion.

Vector search goes through a tiny `VectorIndex` interface with two
implementations - exact NumPy cosine (default) and FAISS (optional,
`pip install faiss-cpu`) - so swapping in a vector database later only
means adding one more class.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25:
    """Okapi BM25 with query-term weights (used for synonym expansion)."""

    def __init__(self, docs_tokens: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(toks) for toks in docs_tokens]
        self.lens = [len(toks) for toks in docs_tokens]
        self.n = len(docs_tokens)
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1.0 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, weighted_query: Sequence[Tuple[str, float]]) -> List[float]:
        out = [0.0] * self.n
        if not self.n:
            return out
        for term, w in weighted_query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f:
                    denom = f + self.k1 * (1.0 - self.b + self.b * self.lens[i] / self.avgdl)
                    out[i] += w * idf * f * (self.k1 + 1.0) / denom
        return out


def rank_desc(scores: Sequence[float]) -> List[int]:
    """Indices sorted by score desc, ties broken by index (deterministic)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #
class NumpyIndex:
    name = "numpy"

    def __init__(self, vectors: np.ndarray):
        self.vectors = vectors.astype(np.float64)

    def search(self, q: np.ndarray, k: int) -> Tuple[List[int], List[float]]:
        sims = self.vectors @ q
        order = rank_desc(sims.tolist())[:k]
        return order, [float(sims[i]) for i in order]


class FaissIndex:
    name = "faiss"

    def __init__(self, vectors: np.ndarray):
        import faiss  # optional dependency

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, q: np.ndarray, k: int) -> Tuple[List[int], List[float]]:
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(q[None, :], dtype=np.float32), k)
        pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        return [p[0] for p in pairs], [p[1] for p in pairs]


def make_index(vectors: np.ndarray, backend: str = "numpy"):
    if backend == "faiss":
        try:
            return FaissIndex(vectors)
        except ImportError:
            log.warning("faiss 未安裝，改用 NumPy 向量索引")
    return NumpyIndex(vectors)


def _l2norm(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


# --------------------------------------------------------------------------- #
# Dense encoders
# --------------------------------------------------------------------------- #
class LSAEncoder:
    """TF-IDF + truncated SVD (latent semantic analysis), pure NumPy.

    Works fully offline and needs no model download; good enough to add
    some "semantic" recall on top of BM25 for a small corpus.
    """

    name = "lsa"

    def __init__(self, n_components: int = 64):
        self.n_components = n_components

    def fit(self, docs_tokens: Sequence[Sequence[str]]) -> np.ndarray:
        vocab: Dict[str, int] = {}
        for toks in docs_tokens:
            for t in toks:
                vocab.setdefault(t, len(vocab))
        self.vocab = vocab
        n = len(docs_tokens)
        x = np.zeros((n, len(vocab)))
        df = np.zeros(len(vocab))
        for i, toks in enumerate(docs_tokens):
            for t, c in Counter(toks).items():
                j = vocab[t]
                x[i, j] = 1.0 + math.log(c)
                df[j] += 1
        self.idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
        x = _l2norm(x * self.idf)
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        k = max(1, min(self.n_components, len(s)))
        self.components = vt[:k]
        return _l2norm(x @ self.components.T)

    def encode_query(self, weighted_query: Sequence[Tuple[str, float]]) -> np.ndarray:
        q = np.zeros(len(self.vocab))
        for t, w in weighted_query:
            j = self.vocab.get(t)
            if j is not None:
                q[j] += w
        q = q * self.idf
        if not q.any():
            return np.zeros(self.components.shape[0])
        q = q / np.linalg.norm(q)
        v = self.components @ q
        nrm = np.linalg.norm(v)
        return v / nrm if nrm else v


class APIEmbedder:
    """OpenAI-compatible /embeddings client with an on-disk cache.

    Works with OpenAI, Azure OpenAI (v1 endpoint), Ollama (`/v1`), vLLM, etc.
    """

    name = "api"

    def __init__(self, base_url: str, api_key: str, model: str, cache_dir: Path,
                 timeout: float = 60.0, client=None):
        import httpx

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if api_key and "azure.com" in self.base_url:
            self.headers["api-key"] = api_key
        self.client = client or httpx.Client(timeout=timeout)
        cache_dir.mkdir(parents=True, exist_ok=True)
        slug = hashlib.sha1(f"{self.base_url}|{model}".encode()).hexdigest()[:10]
        self.cache_path = cache_dir / f"emb_{slug}.json"
        try:
            self.cache: Dict[str, List[float]] = json.loads(self.cache_path.read_text("utf-8"))
        except (OSError, ValueError):
            self.cache = {}

    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, texts: Sequence[str], batch: int = 64) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        for i in range(0, len(missing), batch):
            part = missing[i:i + batch]
            resp = self.client.post(f"{self.base_url}/embeddings", headers=self.headers,
                                    json={"model": self.model, "input": part})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
            for t, d in zip(part, data):
                self.cache[self._key(t)] = d["embedding"]
        if missing:
            try:
                self.cache_path.write_text(json.dumps(self.cache), "utf-8")
            except OSError:
                log.warning("無法寫入 embedding 快取")
        return _l2norm(np.array([self.cache[self._key(t)] for t in texts], dtype=np.float64))


# --------------------------------------------------------------------------- #
# Fusion
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: Dict[str, List[int]], k: int = 60) -> Dict[int, float]:
    fused: Dict[int, float] = {}
    for ranking in rankings.values():
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused
