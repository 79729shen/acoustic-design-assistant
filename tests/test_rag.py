"""Tokenizer, synonyms, chunking, parsers, retrieval, vector backends, embedding API."""
import io
import json
import zipfile

import httpx
import numpy as np
import pytest

from app.rag.chunker import chunk_document
from app.rag.kb import KnowledgeBase
from app.rag.parsers import ParseError, parse_document
from app.rag.retrievers import APIEmbedder, NumpyIndex, make_index
from app.rag.text import expand_query, tokenize


def test_tokenizer_bigrams_and_ascii():
    toks = tokenize("Qtc 是 0.707 的密閉箱")
    assert "qtc" in toks and "0.707" in toks
    assert "密閉" in toks and "閉箱" in toks
    assert tokenize("嗎") == []                # single-char stopword


def test_synonym_expansion_is_weighted_and_cross_lingual():
    weighted = dict(expand_query("bass reflex port 太長"))
    assert weighted["bass"] == 1.0
    assert 0 < weighted["低音"] < 1.0          # added by the synonym group
    assert dict(expand_query("bass reflex", use_synonyms=False)).get("低音") is None


def test_heading_chunker_keeps_section_paths(root):
    doc = parse_document("01_closed_box.md", (root / "knowledge" / "01_closed_box.md").read_bytes())
    chunks = chunk_document(doc)
    assert doc.title.startswith("揚聲器")
    assert any(c.section == "Qtc 的選擇" for c in chunks)
    assert all(len(c.text) <= 600 for c in chunks)
    assert all(c.chunk_id.startswith("01_closed_box#") for c in chunks)


def _docx(paragraphs):
    styles = ('<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
              '<w:style w:styleId="1"><w:name w:val="heading 1"/></w:style>'
              '<w:style w:styleId="2"><w:name w:val="heading 2"/></w:style></w:styles>')
    body = "".join(
        f'<w:p>{"<w:pPr><w:pStyle w:val=%s/></w:pPr>" % json.dumps(s) if s else ""}<w:r><w:t>{t}</w:t></w:r></w:p>'
        for s, t in paragraphs)
    doc = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
           f'<w:body>{body}</w:body></w:document>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", styles)
    return buf.getvalue()


def test_docx_parser_maps_localized_heading_styles():
    data = _docx([("1", "測試文件"), ("2", "洩壓孔決議"), (None, "前腔洩壓孔改為 0.6 mm。")])
    doc = parse_document("notes.docx", data, uploaded=True)
    assert doc.title == "測試文件"
    chunks = chunk_document(doc)
    assert chunks[0].section == "洩壓孔決議"
    assert doc.doc_id.startswith("up_notes_")


def test_pdf_and_big5_and_bad_files(root):
    pdf = parse_document("demo.pdf", (root / "samples" / "upload_demo_design_review.pdf").read_bytes())
    assert "洩壓孔" in pdf.markdown and pdf.kind == "pdf"
    txt = parse_document("big5.txt", "低音反射箱導管".encode("cp950"))
    assert "低音反射箱導管" in txt.markdown
    with pytest.raises(ParseError):
        parse_document("x.exe", b"MZ")
    with pytest.raises(ParseError):
        parse_document("x.docx", b"not a zip")


@pytest.mark.parametrize("query,doc", [
    ("Qi2 的操作頻率是多少？", "06_wireless_charging"),
    ("711 耦合腔是什麼標準？", "04_acoustic_measurement"),
    ("speaker box stuffing increases effective volume?", "01_closed_box"),
    ("the port is too long to fit inside the cabinet", "02_vented_box"),
])
def test_search_modes_find_expected_doc(kb, query, doc):
    for mode in ("bm25", "dense", "hybrid"):
        hits = kb.search(query, k=3, mode=mode)
        assert doc in [h["doc_id"] for h in hits], (mode, query, hits[:1])


def test_hybrid_hits_carry_scores_and_ranks(kb):
    h = kb.search("導管風速太高會怎樣？", k=3)[0]
    assert h["scores"]["bm25"] > 0 and h["scores"]["dense"] is not None and h["scores"]["rrf"] > 0
    assert h["ranks"]["bm25"] >= 1


def test_faiss_and_numpy_agree():
    pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(50, 16))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = vecs[7] + 0.01
    q /= np.linalg.norm(q)
    ids_np, _ = NumpyIndex(vecs).search(q, 5)
    ids_fs, _ = make_index(vecs, "faiss").search(q, 5)
    assert ids_np == ids_fs


def test_upload_and_remove_document(root, tmp_path):
    kb = KnowledgeBase(root / "knowledge", tmp_path)
    n0 = len(kb.chunks)
    doc = kb.add_document("x1.md", "# X1 審查紀錄\n\n## 決議\n\n前腔洩壓孔改為 0.6 mm 並加聲阻網。".encode())
    assert len(kb.chunks) > n0
    assert kb.search("X1 前腔洩壓孔改成多少", k=1)[0]["doc_id"] == doc.doc_id
    kb2 = KnowledgeBase(root / "knowledge", tmp_path)          # persisted across restarts
    assert doc.doc_id in kb2.documents
    assert kb2.remove_document(doc.doc_id) and doc.doc_id not in kb2.documents
    assert not kb2.remove_document("01_closed_box")             # built-in docs are protected


def test_embedding_api_path_with_cache(root, tmp_path):
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-key"
        data = []
        for i, text in enumerate(body["input"]):
            v = np.zeros(32)
            for ch in text:
                v[ord(ch) % 32] += 1.0
            data.append({"index": i, "embedding": v.tolist()})
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    emb = APIEmbedder("https://example.test/v1", "test-key", "fake-embed", tmp_path, client=client)
    kb = KnowledgeBase(root / "knowledge", dense="api", embedder=emb)
    assert kb.stats()["dense"] == "api"
    assert kb.search("無線充電效率", k=3, mode="dense")
    first = calls["n"]
    emb2 = APIEmbedder("https://example.test/v1", "test-key", "fake-embed", tmp_path, client=client)
    KnowledgeBase(root / "knowledge", dense="api", embedder=emb2)
    assert calls["n"] == first          # chunk embeddings served from the on-disk cache


def test_embedding_api_failure_falls_back_to_lsa(root, tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"error": "bad key"})))
    emb = APIEmbedder("https://example.test/v1", "x", "m", tmp_path, client=client)
    kb = KnowledgeBase(root / "knowledge", dense="api", embedder=emb)
    assert kb.stats()["dense"] == "lsa"
    assert any("Embedding API" in w for w in kb.warnings)
