"""Token budgeting helpers.

Exact token counts depend on each provider's tokenizer, so we use a cheap,
conservative estimate (CJK characters ≈ 1 token each, other text ≈ 4
characters per token) to keep prompts within a budget.  Real usage numbers
returned by the API are always preferred when available.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

_CJK = re.compile(r"[　-〿㐀-䶿一-鿿＀-￯]")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def pack_hits(hits: List[Dict], budget: int) -> Tuple[List[Dict], int]:
    """Keep the highest-ranked hits that fit in `budget` estimated tokens."""
    kept, used = [], 0
    for h in hits:
        cost = estimate_tokens(h["text"]) + estimate_tokens(h["doc_title"] + h["section"]) + 8
        if kept and used + cost > budget:
            break
        kept.append(h)
        used += cost
    return kept, used


def trim_history(history: List[Dict], budget: int, max_messages: int = 6) -> List[Dict]:
    """Keep the most recent user/assistant turns within the budget."""
    msgs = [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")][-max_messages:]
    out: List[Dict] = []
    used = 0
    for m in reversed(msgs):
        cost = estimate_tokens(m["content"]) + 4
        if used + cost > budget:
            break
        out.append({"role": m["role"], "content": m["content"]})
        used += cost
    out.reverse()
    while out and out[0]["role"] != "user":   # Anthropic requires the first message to be from the user
        out.pop(0)
    return out
