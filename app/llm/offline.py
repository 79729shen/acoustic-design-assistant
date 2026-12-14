"""Offline mode: deterministic intent routing + tool execution + extractive answers.

Used when no LLM API key is configured (and as a fallback when the LLM call
fails).  The exact same logic is implemented in web/engine.js for the static
GitHub Pages demo; tests/test_parity.py checks both produce identical results.
All patterns live in app/rag/lexicon.json (single source of truth).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from ..rag.text import expand_query, load_lexicon, normalize, tokenize
from ..tools import ToolInputError, run_tool

SENT_RE = re.compile(r"[^。！？\n]+[。！？]?")


def fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return ("%.10g" % v)
    return str(v)


def _contains_kw(text: str, kw: str) -> bool:
    k = normalize(kw)
    if re.fullmatch(r"[\x00-\x7f]+", k):
        return re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", text) is not None
    return k in text


def _get_path(d: Dict, path: str):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


class OfflineRouter:
    def __init__(self, lexicon: Optional[Dict] = None):
        lex = lexicon or load_lexicon()
        r = lex["router"]
        num = r["number"]
        self.params = {}
        for name, spec in r["params"].items():
            self.params[name] = {
                "patterns": [re.compile(p.replace("NUM", num)) for p in spec["patterns"]],
                "units": spec["units"],
                "factors": spec.get("pattern_factors"),
            }
        self.keywords = r["keywords"]
        self.tools = r["tools"]
        self.labels = r["labels"]
        self.examples = r["examples"]
        self.result_fields = r["result_fields"]
        self.tool_names = r["tool_names"]
        self.priority = r["priority"]

    # ----------------------------------------------------------- extraction
    def extract(self, text: str) -> Dict[str, float]:
        t = normalize(text)
        out: Dict[str, float] = {}
        for name, spec in self.params.items():
            for pi, pat in enumerate(spec["patterns"]):
                m = pat.search(t)
                if not m:
                    continue
                unit = (m.group(2) or "") if pat.groups >= 2 else ""
                factor = spec["units"].get(unit, spec["units"].get("", 1))
                pf = spec["factors"][pi] if spec["factors"] else 1
                out[name] = float("%.12g" % (float(m.group(1)) * factor * pf))
                break
        return out

    # -------------------------------------------------------------- routing
    def route(self, text: str) -> Dict:
        t = normalize(text)
        params = self.extract(text)
        kw_hits = {intent: any(_contains_kw(t, k) for k in kws) for intent, kws in self.keywords.items()}
        best: Optional[Tuple[float, int, str]] = None
        for tool in self.priority:
            spec = self.tools[tool]
            either = [x for grp in spec.get("either", []) for x in grp]
            relevant = list(dict.fromkeys(spec["required"] + spec.get("optional", []) + either))
            found = [p for p in relevant if p in params]
            req_found = [p for p in spec["required"] if p in params]
            kw = kw_hits.get(spec["intent"], False)
            if len(found) >= 2 and (kw or len(req_found) >= 3):
                score = 2 * len(req_found) + (len(found) - len(req_found)) + (1.5 if kw else 0.0)
                cand = (score, -self.priority.index(tool), tool)
                if best is None or cand > best:
                    best = cand
        if best is None:
            return {"intent": "rag", "tool": None, "arguments": {}, "missing": [], "params": params}
        tool = best[2]
        spec = self.tools[tool]
        mapping = spec.get("map", {})
        either = [x for grp in spec.get("either", []) for x in grp]
        relevant = list(dict.fromkeys(spec["required"] + spec.get("optional", []) + either))
        args = {mapping.get(p, p): params[p] for p in relevant if p in params}
        missing = [p for p in spec["required"] if p not in params]
        for grp in spec.get("either", []):
            if not any(x in params for x in grp):
                missing.append(grp[0])
        return {"intent": spec["intent"], "tool": tool, "arguments": args, "missing": missing, "params": params}


# ------------------------------------------------------------------ answers
def split_sentences(text: str) -> List[str]:
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*•]|\d+\.)\s+", "", line).strip()
        if not line:
            continue
        for m in SENT_RE.finditer(line):
            s = m.group(0).strip()
            if len(s) >= 6:
                out.append(s)
    return out


def pick_sentences(text: str, weighted: List[Tuple[str, float]], n: int = 2) -> List[str]:
    sents = split_sentences(text)
    if not sents:
        return []
    qw = dict(weighted)
    scored = []
    for i, s in enumerate(sents):
        toks = set(tokenize(s))
        score = sum(w for t, w in qw.items() if t in toks)
        scored.append((score, i))
    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:n]
    top = [x for x in top if x[0] > 0] or [scored[0]]
    return [sents[i] for _, i in sorted(top, key=lambda x: x[1])]


def build_citations(hits: List[Dict]) -> List[Dict]:
    return [{"n": i + 1, "chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "doc_title": h["doc_title"],
             "section": h["section"], "text": h["text"]} for i, h in enumerate(hits)]


def compose_rag(question: str, hits: List[Dict], use_synonyms: bool = True, max_hits: int = 3) -> str:
    if not hits:
        return "知識庫中找不到相關內容。可以換個說法，或到「知識庫」分頁上傳相關文件。"
    weighted = expand_query(question, use_synonyms)
    lines = ["以下整理自知識庫（離線模式：未使用 LLM，內容為原文擷取，請點選出處查看全文）：", ""]
    for i, h in enumerate(hits[:max_hits], start=1):
        sents = pick_sentences(h["text"], weighted)
        lines.append(f"**{h['section']}**（{h['doc_title']}）")
        for s in sents:
            lines.append(f"- {s} [{i}]")
        lines.append("")
    return "\n".join(lines).strip()


def compose_tool(router: OfflineRouter, tool: str, result: Dict, n_cite: int) -> str:
    name = router.tool_names.get(tool, tool)
    lines = [f"**計算結果：{name}**（由 `{tool}` 工具以程式計算）", ""]
    for path, label, unit in router.result_fields.get(tool, []):
        v = _get_path(result["results"], path)
        if v is None:
            continue
        lines.append(f"- {label}：{fmt(v)}{(' ' + unit) if unit else ''}")
    if result.get("interpretation"):
        lines += ["", "**解讀**"] + [f"- {x}" for x in result["interpretation"]]
    if result.get("assumptions"):
        lines += ["", "**模型假設**"] + [f"- {x}" for x in result["assumptions"]]
    if n_cite:
        lines += ["", f"相關理論請參考知識庫出處 [1]" + ("" if n_cite == 1 else f"–[{n_cite}]") + "。"]
    return "\n".join(lines)


def answer_offline(question: str, kb, router: Optional[OfflineRouter] = None, k: int = 4) -> Dict:
    router = router or OfflineRouter()
    route = router.route(question)
    hits = kb.search(question, k=k)
    tool_result = None
    error = None
    if route["tool"] and not route["missing"]:
        try:
            tool_result = run_tool(route["tool"], route["arguments"])
        except ToolInputError as exc:
            error = str(exc)
    if tool_result is not None:
        ref_docs = set(tool_result.get("references", []))
        ref_hits = [h for h in hits if h["doc_id"] in ref_docs][:2] or hits[:1]
        citations = build_citations(ref_hits)
        answer = compose_tool(router, route["tool"], tool_result, len(citations))
    else:
        citations = build_citations(hits[:3])
        answer = compose_rag(question, hits)
        if route["tool"] and route["missing"]:
            labels = "、".join(router.labels.get(p, p) for p in route["missing"])
            got = "、".join(f"{router.labels.get(p, p)}={fmt(v)}" for p, v in route["params"].items()
                           if p in router.tools[route["tool"]]["required"] or p in router.tools[route["tool"]].get("optional", []))
            answer = (f"看起來你想計算 **{router.tool_names[route['tool']]}**，目前已讀到：{got or '（無）'}；"
                      f"還需要：**{labels}**。\n範例：「{router.examples[route['tool']]}」\n\n" + answer)
        elif error:
            answer = f"⚠️ 參數有誤：{error}\n\n" + answer
    return {
        "mode": "offline",
        "intent": route["intent"],
        "tool": route["tool"],
        "arguments": route["arguments"],
        "missing": route["missing"],
        "tool_result": tool_result,
        "answer": answer,
        "citations": citations,
        "retrieval": hits,
    }
