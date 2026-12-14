"""Agent: retrieval-augmented, tool-calling chat loop with streaming events.

Event protocol (also used by the SSE endpoint and the web UI):
    meta        {"mode", "provider", "model"}
    retrieval   {"hits": [...]}                       initial RAG context
    token       {"text": str}                         streamed answer text
    tool_call   {"id", "name", "arguments"}
    tool_result {"id", "name", "result" | "error"}
    warning     {"message"}
    done        {"answer", "citations", "usage", "latency_ms", "steps", ...}
    error       {"message"}
"""
from __future__ import annotations

import json
import re
import time
from typing import AsyncIterator, Dict, List, Optional, Tuple

from pydantic import ValidationError

from ..schemas import ReviewNarrative
from ..tools import TOOL_SPECS, ToolInputError, run_tool
from ..tools.review import design_review
from .offline import OfflineRouter, answer_offline
from .prompts import (
    REVIEW_NARRATIVE_SCHEMA,
    REVIEW_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_user_message,
    format_context,
)
from .providers import LLMError
from .tokens import estimate_tokens, pack_hits, trim_history

SEARCH_TOOL = {
    "name": "search_knowledge_base",
    "description": "以新的關鍵字搜尋工程知識庫（電聲、無線充電、量測、量產測試、DFM）。當 <context> 不足以回答時使用。",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "搜尋關鍵字或問題"}},
        "required": ["query"],
    },
}
CITE_RE = re.compile(r"\[(\d{1,2})\]")


def llm_tool_specs() -> List[Dict]:
    """Tool schemas for the LLM; strip keywords some providers reject."""
    def clean(schema):
        if isinstance(schema, dict):
            return {k: clean(v) for k, v in schema.items() if k not in ("exclusiveMinimum", "exclusiveMaximum")}
        if isinstance(schema, list):
            return [clean(x) for x in schema]
        return schema
    return [clean(t) for t in TOOL_SPECS] + [SEARCH_TOOL]


def _compact_result(result: Dict, limit: int = 2500) -> str:
    """Tool result sent back to the LLM (charts removed to save tokens)."""
    slim = {k: v for k, v in result.items() if k in ("tool", "results", "interpretation", "assumptions")}
    text = json.dumps(slim, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…(截斷)"


def _citations(answer: str, sources: List[Dict]) -> Tuple[List[Dict], List[int]]:
    used = sorted({int(n) for n in CITE_RE.findall(answer)})
    valid, invalid = [], []
    for n in used:
        if 1 <= n <= len(sources):
            h = sources[n - 1]
            valid.append({"n": n, "chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "doc_title": h["doc_title"],
                          "section": h["section"], "text": h["text"]})
        else:
            invalid.append(n)
    return valid, invalid


class Agent:
    def __init__(self, kb, provider=None, settings=None):
        self.kb = kb
        self.provider = provider
        self.settings = settings
        self.router = OfflineRouter()

    @property
    def mode(self) -> str:
        return "llm" if self.provider is not None else "offline"

    # ---------------------------------------------------------------- offline
    async def _offline_events(self, question: str, t0: float, warning: Optional[str] = None) -> AsyncIterator[Dict]:
        res = answer_offline(question, self.kb, self.router)
        yield {"type": "meta", "mode": "offline", "provider": None, "model": None}
        if warning:
            yield {"type": "warning", "message": warning}
        yield {"type": "retrieval", "hits": res["retrieval"]}
        if res["tool"] and res["tool_result"] is not None:
            yield {"type": "tool_call", "id": "offline_0", "name": res["tool"], "arguments": res["arguments"]}
            yield {"type": "tool_result", "id": "offline_0", "name": res["tool"], "result": res["tool_result"]}
        yield {"type": "token", "text": res["answer"]}
        yield {"type": "done", "mode": "offline", "answer": res["answer"], "citations": res["citations"],
               "invalid_citations": [], "usage": {"input_tokens": 0, "output_tokens": 0, "estimated": False},
               "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "steps": 1,
               "intent": res["intent"], "missing": res["missing"], "warnings": [warning] if warning else []}

    # ------------------------------------------------------------------- main
    async def stream(self, question: str, history: Optional[List[Dict]] = None,
                     force_offline: bool = False) -> AsyncIterator[Dict]:
        t0 = time.perf_counter()
        if self.provider is None or force_offline:
            async for ev in self._offline_events(question, t0):
                yield ev
            return

        s = self.settings
        k = s.retrieval_k if s else 5
        hits = self.kb.search(question, k=k)
        hits, _ = pack_hits(hits, s.context_token_budget if s else 2500)
        sources: List[Dict] = list(hits)
        system = SYSTEM_PROMPT
        messages: List[Dict] = trim_history(history or [], s.history_token_budget if s else 1500)
        messages.append({"role": "user", "content": build_user_message(question, format_context(sources))})
        tools = llm_tool_specs()

        yield {"type": "meta", "mode": "llm", "provider": self.provider.label, "model": self.provider.model}
        yield {"type": "retrieval", "hits": sources}

        usage = {"input_tokens": 0, "output_tokens": 0, "estimated": False}
        answer_parts: List[str] = []
        max_steps = s.llm_max_steps if s else 4
        step = 0
        try:
            while True:
                step += 1
                final_step = step > max_steps
                if final_step:
                    messages.append({"role": "user", "content": "請根據以上工具結果直接回答，不要再呼叫工具。"})
                step_text: List[str] = []
                calls: List[Dict] = []
                got_usage = False
                async for ev in self.provider.stream(system, messages, tools,
                                                     max_tokens=s.llm_max_tokens if s else 1200,
                                                     temperature=s.llm_temperature if s else 0.2,
                                                     tool_choice="none" if final_step else "auto"):
                    if ev["type"] == "text":
                        step_text.append(ev["text"])
                        yield {"type": "token", "text": ev["text"]}
                    elif ev["type"] == "tool_call":
                        calls.append(ev)
                    elif ev["type"] == "usage":
                        got_usage = got_usage or ev.get("input_tokens") is not None
                        usage["input_tokens"] += ev.get("input_tokens") or 0
                        usage["output_tokens"] += ev.get("output_tokens") or 0
                text = "".join(step_text)
                if not got_usage:  # provider did not report usage -> estimate
                    usage["estimated"] = True
                    usage["input_tokens"] += estimate_tokens(system) + sum(
                        estimate_tokens(m.get("content") or "") for m in messages)
                    usage["output_tokens"] += estimate_tokens(text)
                answer_parts.append(text)
                if not calls or final_step:
                    break
                messages.append({"role": "assistant", "content": text,
                                 "tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                                                for c in calls]})
                for c in calls:
                    yield {"type": "tool_call", "id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                    content, payload = self._execute(c, sources)
                    yield {"type": "tool_result", "id": c["id"], "name": c["name"], **payload}
                    messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": content})
        except LLMError as exc:
            if not "".join(answer_parts).strip():
                async for ev in self._offline_events(question, t0, f"LLM 呼叫失敗，已改用離線模式：{exc}"):
                    yield ev
                return
            yield {"type": "error", "message": f"LLM 串流中斷：{exc}"}

        answer = "".join(answer_parts).strip()
        citations, invalid = _citations(answer, sources)
        warnings = []
        if invalid:
            warnings.append(f"回答引用了不存在的來源編號：{invalid}")
        yield {"type": "done", "mode": "llm", "answer": answer, "citations": citations,
               "invalid_citations": invalid, "usage": usage,
               "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "steps": step,
               "sources": len(sources), "warnings": warnings}

    def _execute(self, call: Dict, sources: List[Dict]) -> Tuple[str, Dict]:
        name, args = call["name"], call.get("arguments") or {}
        if "_error" in args:
            return json.dumps({"error": args["_error"]}, ensure_ascii=False), {"error": args["_error"]}
        if name == SEARCH_TOOL["name"]:
            query = str(args.get("query", "")).strip()
            new = [h for h in self.kb.search(query, k=3) if h["chunk_id"] not in {s["chunk_id"] for s in sources}]
            start = len(sources) + 1
            sources.extend(new)
            if not new:
                return "沒有找到新的相關內容。", {"result": {"hits": [], "query": query}}
            return format_context(new, start=start), {"result": {"hits": new, "query": query, "start": start}}
        try:
            result = run_tool(name, args)
        except ToolInputError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False), {"error": str(exc)}
        return _compact_result(result), {"result": result}

    async def answer(self, question: str, history: Optional[List[Dict]] = None,
                     force_offline: bool = False) -> Dict:
        """Non-streaming convenience wrapper that collects the event stream."""
        out: Dict = {"tool_calls": [], "tool_results": [], "warnings": []}
        async for ev in self.stream(question, history, force_offline):
            t = ev["type"]
            if t == "meta":
                out.update({"provider": ev["provider"], "model": ev["model"]})
            elif t == "retrieval":
                out["retrieval"] = ev["hits"]
            elif t == "tool_call":
                out["tool_calls"].append(ev)
            elif t == "tool_result":
                out["tool_results"].append(ev)
            elif t == "warning":
                out["warnings"].append(ev["message"])
            elif t == "error":
                out["error"] = ev["message"]
            elif t == "done":
                warnings = out["warnings"] + [w for w in ev.get("warnings", []) if w not in out["warnings"]]
                out.update(ev)
                out["warnings"] = warnings
        out.pop("type", None)
        return out

    # --------------------------------------------------------- design review
    async def review(self, spec: Dict, use_llm: bool = True) -> Dict:
        t0 = time.perf_counter()
        report = design_review(spec)
        report["narrative"] = None
        report["narrative_source"] = "rules"
        if not (use_llm and self.provider is not None):
            report["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return report
        query = f"{report['spec_type']} " + " ".join(f["title"] for f in report["findings"])
        hits, _ = pack_hits(self.kb.search(query, k=4), 1500)
        payload = {k: v for k, v in report.items() if k not in ("charts", "narrative", "narrative_source")}
        user = (f"<spec>\n{json.dumps(spec, ensure_ascii=False)}\n</spec>\n\n"
                f"<rule_engine_result>\n{json.dumps(payload, ensure_ascii=False)}\n</rule_engine_result>\n\n"
                f"<context>\n{format_context(hits)}\n</context>")
        error = None
        for attempt in range(2):
            try:
                out = await self.provider.complete_json(REVIEW_SYSTEM_PROMPT, user, REVIEW_NARRATIVE_SCHEMA,
                                                        "design_review_narrative")
                narrative = ReviewNarrative.model_validate(out["data"]).model_dump()
                ids = {f["id"] for f in report["findings"]}
                narrative["risks"] = [r for r in narrative["risks"] if r["finding_id"] in ids]
                for rec in narrative["recommendations"]:
                    rec["citations"] = [c for c in rec["citations"] if 1 <= c <= len(hits)]
                report.update({"narrative": narrative, "narrative_source": "llm", "usage": out["usage"],
                               "structured_output_method": out["method"],
                               "citations": [{"n": i + 1, "doc_title": h["doc_title"], "section": h["section"],
                                              "chunk_id": h["chunk_id"], "text": h["text"]}
                                             for i, h in enumerate(hits)]})
                break
            except ValidationError as exc:
                error = f"結構化輸出驗證失敗：{exc.errors()[:3]}"
                user += f"\n\n上一次輸出未通過 JSON Schema 驗證：{error}。請修正後重新輸出。"
            except (LLMError, ValueError, KeyError) as exc:
                error = f"LLM 呼叫失敗：{exc}"
                break
        if report["narrative"] is None:
            report["warning"] = (error or "LLM 未產生審查意見") + "（已顯示規則引擎結果）"
        report["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return report
