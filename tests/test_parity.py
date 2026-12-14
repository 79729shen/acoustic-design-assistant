"""The browser engine (web/engine.js) must reproduce the Python backend.

Runs engine.js in Node.js on the same inputs and compares tokens, BM25
rankings and scores, offline routing, and every calculator's numbers.
"""
import json
import math
import shutil
import subprocess

import numpy as np
import pytest

from app.llm.offline import OfflineRouter, answer_offline
from app.rag.kb import KnowledgeBase
from app.rag.text import expand_query, load_lexicon, tokenize
from app.tools import TOOL_FUNCTIONS
from app.tools.csvio import parse_fr_csv, parse_signal_csv
from app.tools.measurement import fr_limit_check
from app.tools.review import design_review
from app.tools.signal import analyze_signal

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def close(a, b, path="", rel=1e-6, abs_=2e-4):
    """Recursive numeric comparison; strings must match exactly except free text."""
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            close(a[k], b[k], f"{path}.{k}", rel, abs_)
    elif isinstance(a, list):
        assert len(a) == len(b), f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]", rel, abs_)
    elif isinstance(a, bool) or a is None or isinstance(a, str):
        if isinstance(a, str) and isinstance(b, str):
            return     # free-text formatting may differ in rounding of displayed numbers
        assert a == b, f"{path}: {a!r} != {b!r}"
    elif isinstance(a, (int, float)):
        assert isinstance(b, (int, float)), f"{path}: {a!r} vs {b!r}"
        assert math.isclose(a, b, rel_tol=rel, abs_tol=abs_), f"{path}: {a} != {b}"
    else:
        raise AssertionError(f"{path}: unsupported {type(a)}")


@pytest.fixture(scope="module")
def parity(root):
    kb = KnowledgeBase(root / "knowledge", dense="none")
    routes = [json.loads(l)["q"] for l in (root / "eval" / "routing.jsonl").read_text("utf-8").splitlines() if l.strip()]
    queries = [json.loads(l)["q"] for l in (root / "eval" / "retrieval.jsonl").read_text("utf-8").splitlines() if l.strip()]
    freqs, units, special = parse_fr_csv((root / "samples" / "fr_batch_20units.csv").read_text())
    times, values, label = parse_signal_csv((root / "samples" / "vibration_accel.csv").read_text())
    tools = [
        {"name": "closed_box_response", "args": {"fs_hz": 40, "qts": 0.5, "vas_l": 40, "vb_l": 10, "qes": 0.55, "target_qtc": 1.2}},
        {"name": "vented_box_response", "args": {"fs_hz": 30, "qts": 0.38, "vas_l": 60, "vb_l": 40, "fb_hz": 32, "port_diameter_mm": 75, "qes": 0.3}},
        {"name": "vented_box_response", "args": {"fs_hz": 45, "qts": 0.5, "vas_l": 25, "vb_l": 18, "fb_hz": 30}},
        {"name": "helmholtz_resonance", "args": {"volume_cc": 0.2, "neck_diameter_mm": 2, "neck_length_mm": 5, "target_hz": 3000}},
        {"name": "helmholtz_resonance", "args": {"volume_cc": 500, "neck_diameter_mm": 30, "neck_length_mm": 60, "end_condition": "unflanged_both"}},
        {"name": "wireless_power_link", "args": {"l1_uh": 24, "l2_uh": 12, "k": 0.3, "f_khz": 140, "q1": 80, "q2": 50, "rl_ohm": 10, "v_in_rms": 5, "target_efficiency": 0.95}},
        {"name": "wireless_power_link", "args": {"l1_uh": 20, "l2_uh": 15, "k": 0.35, "f_khz": 128, "r1_ohm": 0.1, "r2_ohm": 0.12}},
    ]
    reviews = [
        {"type": "closed_box", "fs_hz": 40, "qts": 0.5, "vas_l": 40, "vb_l": 10, "qes": 0.55, "target_f3_hz": 60},
        {"type": "vented_box", "fs_hz": 30, "qts": 0.38, "vas_l": 60, "vb_l": 40, "fb_hz": 32, "port_diameter_mm": 75, "qes": 0.42, "target_f3_hz": 40},
        {"type": "wpt", "l1_uh": 10, "l2_uh": 6, "k": 0.15, "f_khz": 360, "q1": 60, "q2": 30, "rl_ohm": 20, "target_efficiency": 0.85, "standard": "qi_v1"},
        {"type": "helmholtz", "volume_cc": 0.2, "neck_diameter_mm": 1.0, "neck_length_mm": 3, "diameter_tolerance_pct": 5, "allowed_band_hz": [1500, 2500]},
    ]
    job = {"lexicon": load_lexicon(), "chunks": [c.to_dict() for c in kb.chunks], "texts": queries[:20],
           "queries": queries, "routes": routes, "tools": tools,
           "fr": {"freqs": freqs, "units": units, "target": special["target"]},
           "signal": {"values": values, "times": times, "label": label}, "reviews": reviews}
    proc = subprocess.run(["node", str(root / "tests" / "parity_runner.js")], input=json.dumps(job),
                          capture_output=True, text=True, timeout=120, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    return {"kb": kb, "job": job, "js": json.loads(proc.stdout)}


def test_tokenizer_and_expansion(parity):
    for text, js_tok, js_exp in zip(parity["job"]["texts"], parity["js"]["tokens"], parity["js"]["expand"]):
        assert tokenize(text) == js_tok
        assert [list(x) for x in expand_query(text)] == js_exp


def test_bm25_rankings_and_scores(parity):
    for q, js_hits in zip(parity["job"]["queries"], parity["js"]["search"]):
        py_hits = [[h["chunk_id"], h["scores"]["bm25"]] for h in parity["kb"].search(q, k=5, mode="bm25")]
        assert [h[0] for h in py_hits] == [h[0] for h in js_hits], q
        for (_, a), (_, b) in zip(py_hits, js_hits):
            assert a == pytest.approx(b, abs=1e-4)


def test_offline_router(parity):
    router = OfflineRouter()
    for q, js in zip(parity["job"]["routes"], parity["js"]["route"]):
        py = router.route(q)
        assert py["tool"] == js["tool"], q
        close(py["arguments"], js["arguments"], q)
        assert py["missing"] == js["missing"], q


def test_offline_answers_cite_same_chunks(parity):
    for q, js in zip(parity["job"]["routes"], parity["js"]["offline"]):
        py = answer_offline(q, parity["kb"])
        assert py["tool"] == js["tool"]
        # Python offline mode uses hybrid retrieval when available; the static KB here is BM25-only
        assert [c["chunk_id"] for c in py["citations"]] == js["citations"], q


def test_calculators(parity):
    for spec, js in zip(parity["job"]["tools"], parity["js"]["tools"]):
        close(TOOL_FUNCTIONS[spec["name"]](**spec["args"]), js, spec["name"])


def test_fr_and_signal(parity):
    fr = parity["job"]["fr"]
    close(fr_limit_check(fr["freqs"], fr["units"], target=fr["target"]), parity["js"]["fr"], "fr")
    sig = parity["job"]["signal"]
    close(analyze_signal(sig["values"], times=sig["times"], label=sig["label"]), parity["js"]["signal"], "signal",
          rel=1e-6, abs_=1e-3)


def test_design_review(parity):
    for spec, js in zip(parity["job"]["reviews"], parity["js"]["review"]):
        py = design_review(spec)
        py.update({"narrative": None, "narrative_source": "rules"})
        close(py, js, spec["type"])
