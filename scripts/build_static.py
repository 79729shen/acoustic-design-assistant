"""Build the static GitHub Pages demo into ./docs.

The static site reuses the same web UI; web/engine.js runs retrieval (BM25 +
synonyms), the offline router and all calculators in the browser, so the
demo works with no server and no API key.

    python scripts/build_static.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import VERSION  # noqa: E402
from app.rag.kb import KnowledgeBase  # noqa: E402
from app.rag.text import load_lexicon  # noqa: E402
from app.tools import TOOL_SPECS  # noqa: E402

OUT = ROOT / "docs"
SAMPLE_FILES = ["fr_batch_20units.csv", "fr_single_unit.csv", "vibration_accel.csv", "audio_1khz_thd.csv",
                "upload_demo_design_review.md", "upload_demo_design_review.pdf", "upload_demo_design_review.docx"]


def main() -> None:
    kb = KnowledgeBase(ROOT / "knowledge", upload_dir=None, dense="none")
    stats = kb.stats()
    stats.update({"dense": "瀏覽器版僅 BM25", "vector_backend": "—"})
    docs = []
    for d in kb.list_documents():
        full = kb.get_document(d["doc_id"])
        docs.append({k: full[k] for k in ("doc_id", "title", "source", "kind", "uploaded", "markdown")} |
                    {"n_chunks": d["n_chunks"]})
    eval_path = ROOT / "eval" / "results.json"
    data = {
        "version": VERSION,
        "lexicon": load_lexicon(),
        "chunks": [c.to_dict() for c in kb.chunks],
        "documents": docs,
        "stats": stats,
        "tools": TOOL_SPECS,
        "eval": json.loads(eval_path.read_text("utf-8")) if eval_path.exists() else None,
    }

    if OUT.exists():
        for p in OUT.iterdir():
            if p.name in ("screenshots",):      # keep README screenshots
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    OUT.mkdir(exist_ok=True)
    for p in (ROOT / "web").iterdir():
        if p.name == "config.js":
            continue
        dest = OUT / p.name
        shutil.copytree(p, dest) if p.is_dir() else shutil.copy2(p, dest)
    (OUT / "config.js").write_text("window.ADA_CONFIG = { mode: 'static' };\n", "utf-8")
    (OUT / "data").mkdir(exist_ok=True)
    (OUT / "data" / "index.json").write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    (OUT / "samples").mkdir(exist_ok=True)
    for name in SAMPLE_FILES:
        src = ROOT / "samples" / name
        if src.exists():
            shutil.copy2(src, OUT / "samples" / name)
    (OUT / ".nojekyll").write_text("", "utf-8")
    size = (OUT / "data" / "index.json").stat().st_size
    print(f"static site built in {OUT} ({len(kb.chunks)} chunks, index.json {size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
