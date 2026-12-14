"""Tokenisation, stop words and domain-synonym query expansion.

Design choice: Chinese text is indexed as overlapping character bigrams
(the same idea as Lucene's CJKAnalyzer) instead of a dictionary-based word
segmenter.  Reasons:

* no dictionary to maintain for domain terms (Qtc, 亥姆霍茲, 低音反射 ...);
* deterministic and tiny, so the browser engine (web/engine.js) produces
  exactly the same tokens -> retrieval results can be parity-tested;
* bigrams work well with BM25 for short technical queries.

English words / numbers are kept as whole lower-cased tokens.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

LEXICON_PATH = Path(__file__).with_name("lexicon.json")
_CJK_RANGE = "㐀-䶿一-鿿豈-﫿"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[" + _CJK_RANGE + r"]+")
_CJK_CHAR = re.compile("[" + _CJK_RANGE + "]")
_ASCII_ONLY = re.compile(r"^[\x00-\x7f]+$")


@lru_cache(maxsize=1)
def load_lexicon(path: str = str(LEXICON_PATH)) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def tokenize(text: str, stopwords: frozenset | None = None) -> List[str]:
    if stopwords is None:
        stopwords = frozenset(load_lexicon()["stopwords"])
    out: List[str] = []
    for m in TOKEN_RE.finditer(normalize(text)):
        s = m.group(0)
        if _CJK_CHAR.match(s[0]):
            if len(s) == 1:
                out.append(s)
            else:
                out.extend(s[i:i + 2] for i in range(len(s) - 1))
        else:
            out.append(s)
    return [t for t in out if t not in stopwords]


def _variant_in_query(variant: str, qnorm: str, qtokens: set) -> bool:
    v = normalize(variant)
    if _ASCII_ONLY.match(v):
        vt = tokenize(v, frozenset())
        return bool(vt) and all(t in qtokens for t in vt)
    return v in qnorm


def expand_query(query: str, use_synonyms: bool = True, lexicon: Dict | None = None) -> List[Tuple[str, float]]:
    """Return weighted query tokens: original tokens weight 1.0, synonym
    tokens (from matching synonym groups) weight `synonym_weight`.
    `lexicon` overrides the default lexicon (used by eval experiments)."""
    lex = lexicon or load_lexicon()
    stop = frozenset(lex["stopwords"])
    base = tokenize(query, stop)
    weights: Dict[str, float] = {}
    for t in base:
        weights[t] = 1.0
    if use_synonyms:
        qnorm = normalize(query)
        qtokens = set(tokenize(query, frozenset()))
        w = float(lex["synonym_weight"])
        for group in lex["synonyms"]:
            if any(_variant_in_query(v, qnorm, qtokens) for v in group):
                for v in group:
                    for t in tokenize(v, stop):
                        if t not in weights:
                            weights[t] = w
    return list(weights.items())
