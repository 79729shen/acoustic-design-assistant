"""Retrieval + routing evaluation.

Usage:  python -m eval.run_eval            (prints a Markdown table, writes eval/results.json)

Experiments compare chunking strategy, synonym expansion and retriever type
on a small hand-written question set (dev = used while tuning, test = kept
aside).  The set is small and written by the author, so treat the numbers as
regression tests / relative comparisons, not as a benchmark.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.llm.offline import OfflineRouter  # noqa: E402
from app.rag.kb import KnowledgeBase  # noqa: E402
from app.rag.text import load_lexicon  # noqa: E402

EXPERIMENTS = [
    {"id": "A", "name": "固定長度切片 + BM25", "chunking": "fixed", "mode": "bm25", "synonyms": False},
    {"id": "B", "name": "標題感知切片 + BM25", "chunking": "heading", "mode": "bm25", "synonyms": False},
    {"id": "C1", "name": "B + 同義詞 v1（權重 0.6）", "chunking": "heading", "mode": "bm25", "synonyms": True,
     "lexicon": "v1"},
    {"id": "C2", "name": "B + 同義詞 v2（權重 0.4、移除泛用詞）", "chunking": "heading", "mode": "bm25",
     "synonyms": True},
    {"id": "D", "name": "LSA 密集檢索（TF-IDF+SVD）", "chunking": "heading", "mode": "dense", "synonyms": True},
    {"id": "E", "name": "Hybrid：C2 + D（RRF 融合）", "chunking": "heading", "mode": "hybrid", "synonyms": True},
]


def lexicon_v1() -> Dict:
    """The first synonym list (before error analysis): weight 0.6 and the
    over-generic variant 「失真」 inside the THD group."""
    lex = copy.deepcopy(load_lexicon())
    lex["synonym_weight"] = 0.6
    for group in lex["synonyms"]:
        if "thd" in group and "失真" not in group:
            group.append("失真")
    return lex


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def eval_retrieval(kb: KnowledgeBase, items: List[Dict], mode: str, synonyms: bool,
                   lexicon: Dict | None = None) -> Dict:
    hit = {1: 0, 3: 0, 5: 0}
    mrr = 0.0
    sec1 = 0
    sec3 = 0
    sec_total = 0
    misses = []
    t0 = time.perf_counter()
    for it in items:
        hits = kb.search(it["q"], k=10, mode=mode, use_synonyms=synonyms, lexicon=lexicon)
        rank = next((i + 1 for i, h in enumerate(hits) if h["doc_id"] in it["docs"]), None)
        for k in hit:
            if rank is not None and rank <= k:
                hit[k] += 1
        mrr += 1.0 / rank if rank else 0.0
        if it.get("section"):
            sec_total += 1
            if any(h["doc_id"] in it["docs"] and it["section"] in h["section"] for h in hits[:3]):
                sec3 += 1
            if hits and hits[0]["doc_id"] in it["docs"] and it["section"] in hits[0]["section"]:
                sec1 += 1
        if rank != 1:
            misses.append({"id": it["id"], "q": it["q"], "rank": rank,
                           "top1": f"{hits[0]['doc_id']} / {hits[0]['section']}" if hits else None})
    n = len(items)
    ms = (time.perf_counter() - t0) * 1000 / max(n, 1)
    return {"n": n, "hit@1": hit[1] / n, "hit@3": hit[3] / n, "hit@5": hit[5] / n, "mrr": mrr / n,
            "section@1": (sec1 / sec_total) if sec_total else None,
            "section@3": (sec3 / sec_total) if sec_total else None, "ms_per_query": round(ms, 2),
            "misses": misses}


def eval_routing(items: List[Dict]) -> Dict:
    router = OfflineRouter()
    correct_tool = 0
    correct_args = 0
    failures = []
    for it in items:
        r = router.route(it["q"])
        got_tool = r["tool"] if r["tool"] else "rag"
        ok_tool = got_tool == it["tool"]
        ok_args = ok_tool and all(
            k in r["arguments"] and math.isclose(r["arguments"][k], v, rel_tol=1e-9)
            for k, v in it["params"].items()) and sorted(r["missing"]) == sorted(it["missing"])
        correct_tool += ok_tool
        correct_args += ok_args
        if not (ok_tool and ok_args):
            failures.append({"id": it["id"], "q": it["q"], "expected": it["tool"], "got": got_tool,
                             "args": r["arguments"], "missing": r["missing"]})
    n = len(items)
    return {"n": n, "tool_accuracy": correct_tool / n, "exact_args_accuracy": correct_args / n,
            "failures": failures}


def main() -> Dict:
    items = load_jsonl(ROOT / "eval" / "retrieval.jsonl")
    splits = {s: [i for i in items if i["split"] == s] for s in ("dev", "test", "hard")}
    results = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "experiments": []}
    kbs: Dict[str, KnowledgeBase] = {}
    for exp in EXPERIMENTS:
        key = exp["chunking"]
        if key not in kbs:
            kbs[key] = KnowledgeBase(ROOT / "knowledge", chunking=key)
        kb = kbs[key]
        row = {**exp, "n_chunks": len(kb.chunks)}
        lex = lexicon_v1() if exp.get("lexicon") == "v1" else None
        for split, its in splits.items():
            row[split] = eval_retrieval(kb, its, exp["mode"], exp["synonyms"], lex)
            if exp["chunking"] == "fixed":   # fixed windows have no section names
                row[split]["section@1"] = row[split]["section@3"] = None
        results["experiments"].append(row)
    results["routing"] = eval_routing(load_jsonl(ROOT / "eval" / "routing.jsonl"))
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")

    print("| 實驗 | 設定 | dev Hit@1 | dev Sec@1 | test Hit@1 | test Sec@1 | hard Hit@1 | hard Hit@3 | hard MRR | hard Sec@1 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in results["experiments"]:
        d, t, h = row["dev"], row["test"], row["hard"]
        f = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"| {row['id']} | {row['name']} | {f(d['hit@1'])} | {f(d['section@1'])} | {f(t['hit@1'])} | "
              f"{f(t['section@1'])} | {f(h['hit@1'])} | {f(h['hit@3'])} | {h['mrr']:.3f} | {f(h['section@1'])} |")
    ro = results["routing"]
    print(f"\n工具路由（{ro['n']} 題）：工具選擇正確率 {ro['tool_accuracy']:.2%}，參數完全正確率 {ro['exact_args_accuracy']:.2%}")
    for f in ro["failures"]:
        print("  ROUTING FAIL:", f)
    return results


if __name__ == "__main__":
    main()
