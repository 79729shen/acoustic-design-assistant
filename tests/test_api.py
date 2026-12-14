"""FastAPI endpoints (offline mode, no network)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture()
def client(offline_settings):
    with TestClient(create_app(offline_settings)) as c:
        yield c


def test_health_and_config(client):
    assert client.get("/api/health").json()["status"] == "ok"
    cfg = client.get("/api/config").json()
    assert cfg["mode"] == "offline" and cfg["knowledge"]["documents"] >= 10
    assert {t["name"] for t in cfg["tools"]} == {"closed_box_response", "vented_box_response",
                                                  "helmholtz_resonance", "wireless_power_link"}


def test_chat_offline_tool_route(client):
    r = client.post("/api/chat", json={"question": "Fs=40Hz, Qts=0.35, Vas=30L 放進 15L 密閉箱"}).json()
    assert r["mode"] == "offline" and r["intent"] == "closed_box"
    assert r["tool_results"][0]["result"]["results"]["qtc"] == pytest.approx(0.6062)
    assert r["citations"]


def test_chat_missing_parameters_message(client):
    r = client.post("/api/chat", json={"question": "Fs 40 Hz、Qts 0.35 的單體放 15 L 密閉箱 f3 多少？"}).json()
    assert "Vas" in r["answer"] and r["missing"] == ["vas_l"]


def test_chat_stream_sse(client):
    with client.stream("POST", "/api/chat/stream", json={"question": "THD 是什麼？"}) as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(l[5:]) for l in resp.iter_lines() if l.startswith("data:")]
    assert [e["type"] for e in events][0] == "meta" and events[-1]["type"] == "done"


def test_chat_validation_error(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


def test_search_modes(client):
    for mode in ("bm25", "dense", "hybrid"):
        r = client.post("/api/search", json={"query": "Litz wire 有什麼用", "mode": mode}).json()
        assert r["hits"][0]["doc_id"] == "06_wireless_charging"


def test_tool_endpoint_and_errors(client):
    ok = client.post("/api/tools/wireless_power_link",
                     json={"arguments": {"l1_uh": 24, "l2_uh": 12, "k": 0.3, "f_khz": 140, "q1": 80, "q2": 50}})
    assert ok.json()["results"]["eta_max_pct"] == 90.0
    bad = client.post("/api/tools/closed_box_response", json={"arguments": {"fs_hz": -1, "qts": 0.3, "vas_l": 1, "vb_l": 1}})
    assert bad.status_code == 422 and "fs_hz" in bad.json()["detail"]
    assert client.post("/api/tools/nope", json={"arguments": {}}).status_code == 404


def test_measurement_endpoints(client, root):
    fr = client.post("/api/analyze/fr", json={"csv_text": (root / "samples" / "fr_batch_20units.csv").read_text()})
    assert fr.json()["results"]["yield_pct"] == 85.0
    sig = client.post("/api/analyze/signal", json={"csv_text": (root / "samples" / "audio_1khz_thd.csv").read_text()})
    assert sig.json()["results"]["thd_pct"] == pytest.approx(1.05, abs=0.01)
    assert sig.json()["results"]["snr_db"] == pytest.approx(77.0, abs=1.0)   # sample generated with SNR 77 dB
    up = client.post("/api/analyze/fr/upload", files={"file": ("u.csv", (root / "samples" / "fr_single_unit.csv").read_bytes())})
    assert up.json()["results"]["units"][0]["pass"] is False
    assert client.post("/api/analyze/fr", json={"csv_text": "a,b\nx,y"}).status_code == 422


def test_review_endpoint(client):
    r = client.post("/api/review", json={"spec": {"type": "helmholtz", "volume_cc": 0.2, "neck_diameter_mm": 2,
                                                   "neck_length_mm": 5}}).json()
    assert r["verdict"] in ("pass", "warning") and r["narrative_source"] == "rules"


def test_document_upload_roundtrip(client, root):
    data = (root / "samples" / "upload_demo_design_review.docx").read_bytes()
    up = client.post("/api/documents", files={"file": ("x1_review.docx", data)}).json()
    assert up["kind"] == "docx"
    r = client.post("/api/chat", json={"question": "X1 專案前腔洩壓孔改成多少？"}).json()
    assert r["citations"][0]["doc_id"] == up["doc_id"]
    assert client.delete(f"/api/documents/{up['doc_id']}").status_code == 200
    assert client.delete("/api/documents/01_closed_box").status_code == 404


def test_static_ui_is_served(client):
    html = client.get("/").text
    assert "Acoustic Design Assistant" in html and "engine.js" in html
    assert client.get("/samples/fr_single_unit.csv").status_code == 200
