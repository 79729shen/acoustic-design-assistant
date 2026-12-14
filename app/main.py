"""FastAPI application: REST + SSE API and the single-page web UI.

Run:  uvicorn app.main:app --reload      then open http://localhost:8000
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, VERSION, Settings
from .llm.agent import Agent
from .llm.providers import AnthropicProvider, OpenAICompatibleProvider
from .rag.kb import KnowledgeBase
from .rag.parsers import ParseError
from .rag.retrievers import APIEmbedder
from .schemas import (
    ChatRequest,
    FRAnalyzeRequest,
    ReviewRequest,
    SearchRequest,
    SignalAnalyzeRequest,
    ToolRequest,
)
from .tools import API_FUNCTIONS, TOOL_SPECS, ToolInputError, run_tool
from .tools.csvio import parse_fr_csv, parse_signal_csv
from .tools.measurement import fr_limit_check
from .tools.signal import analyze_signal

log = logging.getLogger("ada")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def build_provider(s: Settings):
    p = s.resolved_provider
    if p == "anthropic":
        return AnthropicProvider(api_key=s.llm_api_key, model=s.llm_model,
                                 base_url=s.llm_base_url or "https://api.anthropic.com")
    if p == "openai":
        return OpenAICompatibleProvider(base_url=s.llm_base_url or "https://api.openai.com/v1",
                                        api_key=s.llm_api_key, model=s.llm_model)
    return None


def build_kb(s: Settings) -> KnowledgeBase:
    embedder = None
    dense = "lsa"
    if s.embeddings_enabled:
        embedder = APIEmbedder(base_url=s.embedding_base_url or s.llm_base_url,
                               api_key=s.embedding_api_key or s.llm_api_key,
                               model=s.embedding_model, cache_dir=s.cache_dir)
        dense = "api"
    return KnowledgeBase(s.knowledge_dir, s.upload_dir, chunking=s.chunking, max_chars=s.chunk_max_chars,
                         dense=dense, vector_backend=s.vector_backend, embedder=embedder)


def create_app(settings: Optional[Settings] = None, provider=None, kb: Optional[KnowledgeBase] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: Dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["kb"] = kb or build_kb(settings)
        state["agent"] = Agent(state["kb"], provider if provider is not None else build_provider(settings), settings)
        log.info("Knowledge base ready: %s", state["kb"].stats())
        log.info("Mode: %s", state["agent"].mode)
        yield

    app = FastAPI(title="Acoustic Design Assistant API", version=VERSION, lifespan=lifespan,
                  description="RAG + function-calling AI assistant for electro-acoustic and WPT engineering.")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                       allow_headers=["*"])

    @app.exception_handler(ToolInputError)
    async def _tool_error(_: Request, exc: ToolInputError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ParseError)
    async def _parse_error(_: Request, exc: ParseError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    # ----------------------------------------------------------------- meta
    @app.get("/api/health")
    async def health():
        return {"status": "ok", "version": VERSION}

    @app.get("/api/config")
    async def config():
        agent: Agent = state["agent"]
        p = agent.provider
        return {"version": VERSION, "mode": agent.mode,
                "provider": p.label if p else None, "model": p.model if p else None,
                "knowledge": state["kb"].stats(), "tools": TOOL_SPECS,
                "settings": {"retrieval_k": settings.retrieval_k,
                             "context_token_budget": settings.context_token_budget,
                             "max_steps": settings.llm_max_steps}}

    # ----------------------------------------------------------------- chat
    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        agent: Agent = state["agent"]
        return await agent.answer(req.question, [m.model_dump() for m in req.history],
                                  force_offline=req.mode == "offline")

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest):
        agent: Agent = state["agent"]

        async def gen():
            try:
                async for ev in agent.stream(req.question, [m.model_dump() for m in req.history],
                                             force_offline=req.mode == "offline"):
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as exc:  # never leave the client hanging
                log.exception("stream failed")
                err = {"type": "error", "message": f"伺服器錯誤：{exc}"}
                yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------ retrieval
    @app.post("/api/search")
    async def search(req: SearchRequest):
        t0 = time.perf_counter()
        hits = state["kb"].search(req.query, k=req.k, mode=req.mode, use_synonyms=req.synonyms)
        return {"query": req.query, "mode": req.mode, "hits": hits,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

    @app.get("/api/documents")
    async def documents():
        return {"documents": state["kb"].list_documents(), "stats": state["kb"].stats()}

    @app.get("/api/documents/{doc_id}")
    async def document(doc_id: str):
        doc = state["kb"].get_document(doc_id)
        if not doc:
            raise HTTPException(404, "找不到文件")
        return doc

    @app.post("/api/documents")
    async def upload(file: UploadFile = File(...)):
        data = await file.read()
        doc = state["kb"].add_document(file.filename or "upload.txt", data)
        return {"doc_id": doc.doc_id, "title": doc.title, "kind": doc.kind, "stats": state["kb"].stats()}

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str):
        if not state["kb"].remove_document(doc_id):
            raise HTTPException(404, "只能刪除使用者上傳的文件")
        return {"deleted": doc_id}

    # ---------------------------------------------------------------- tools
    @app.get("/api/tools")
    async def tools():
        return {"tools": TOOL_SPECS}

    @app.post("/api/tools/{name}")
    async def tool(name: str, req: ToolRequest):
        if name not in API_FUNCTIONS:
            raise HTTPException(404, f"未知的工具：{name}")
        return run_tool(name, req.arguments)

    @app.post("/api/analyze/fr")
    async def analyze_fr(req: FRAnalyzeRequest):
        freqs, units, special = parse_fr_csv(req.csv_text)
        return fr_limit_check(freqs, units, target=special["target"], upper=special["upper"],
                              lower=special["lower"], mask=req.mask, normalize_at_hz=req.normalize_at_hz,
                              sensitivity_tolerance_db=req.sensitivity_tolerance_db)

    @app.post("/api/analyze/fr/upload")
    async def analyze_fr_upload(file: UploadFile = File(...), normalize_at_hz: Optional[float] = Form(1000.0)):
        text = (await file.read()).decode("utf-8-sig", errors="replace")
        return await analyze_fr(FRAnalyzeRequest(csv_text=text, normalize_at_hz=normalize_at_hz))

    @app.post("/api/analyze/signal")
    async def analyze_sig(req: SignalAnalyzeRequest):
        times, values, label = parse_signal_csv(req.csv_text, req.column)
        return analyze_signal(values, fs_hz=req.fs_hz, times=None if req.fs_hz else times,
                              n_harmonics=req.n_harmonics, label=label)

    @app.post("/api/review")
    async def review(req: ReviewRequest):
        return await state["agent"].review(req.spec, use_llm=req.use_llm)

    @app.get("/api/eval")
    async def eval_results():
        path = ROOT / "eval" / "results.json"
        if not path.exists():
            raise HTTPException(404, "尚未產生評估結果，請執行 python -m eval.run_eval")
        return json.loads(path.read_text("utf-8"))

    # --------------------------------------------------------------- static
    samples = ROOT / "samples"
    if samples.exists():
        app.mount("/samples", StaticFiles(directory=samples), name="samples")
    web = ROOT / "web"

    @app.get("/")
    async def index():
        return FileResponse(web / "index.html")

    app.mount("/", StaticFiles(directory=web), name="web")
    return app


app = create_app()
