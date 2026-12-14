"""Configuration from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.0.0"


def load_dotenv(path: Path) -> None:
    """Minimal .env loader (no extra dependency). Real env vars take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key.strip(), value)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    llm_provider: str = ""            # openai | anthropic | none ("" = auto)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1200
    llm_max_steps: int = 4
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    vector_backend: str = "numpy"
    chunking: str = "heading"
    chunk_max_chars: int = 600
    retrieval_k: int = 5
    context_token_budget: int = 2500
    history_token_budget: int = 1500
    knowledge_dir: Path = ROOT / "knowledge"
    upload_dir: Path = ROOT / "data" / "uploads"
    cache_dir: Path = ROOT / "data" / "cache"
    cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"])

    @classmethod
    def from_env(cls, dotenv: Optional[Path] = ROOT / ".env") -> "Settings":
        if dotenv is not None:
            load_dotenv(dotenv)
        s = cls(
            llm_provider=_env("LLM_PROVIDER").lower(),
            llm_base_url=_env("LLM_BASE_URL"),
            llm_api_key=_env("LLM_API_KEY"),
            llm_model=_env("LLM_MODEL"),
            llm_temperature=float(_env("LLM_TEMPERATURE", "0.2")),
            llm_max_tokens=int(_env("LLM_MAX_TOKENS", "1200")),
            llm_max_steps=int(_env("LLM_MAX_STEPS", "4")),
            embedding_base_url=_env("EMBEDDING_BASE_URL"),
            embedding_api_key=_env("EMBEDDING_API_KEY"),
            embedding_model=_env("EMBEDDING_MODEL"),
            vector_backend=_env("VECTOR_BACKEND", "numpy").lower(),
            chunking=_env("CHUNKING", "heading").lower(),
            chunk_max_chars=int(_env("CHUNK_MAX_CHARS", "600")),
            retrieval_k=int(_env("RETRIEVAL_K", "5")),
            context_token_budget=int(_env("CONTEXT_TOKEN_BUDGET", "2500")),
        )
        origins = _env("CORS_ORIGINS")
        if origins:
            s.cors_origins = [o.strip() for o in origins.split(",") if o.strip()]
        if _env("KNOWLEDGE_DIR"):
            s.knowledge_dir = Path(_env("KNOWLEDGE_DIR"))
        if _env("DATA_DIR"):
            s.upload_dir = Path(_env("DATA_DIR")) / "uploads"
            s.cache_dir = Path(_env("DATA_DIR")) / "cache"
        return s

    @property
    def resolved_provider(self) -> str:
        p = self.llm_provider
        if p in ("none", "offline"):
            return "none"
        if not p:
            if "anthropic.com" in self.llm_base_url:
                p = "anthropic"
            elif self.llm_api_key or self._is_local(self.llm_base_url):
                p = "openai"
            else:
                return "none"
        if p == "anthropic" and not self.llm_api_key:
            return "none"
        if p == "openai" and not (self.llm_api_key or self._is_local(self.llm_base_url)):
            return "none"
        if not self.llm_model:
            return "none"
        return p

    @staticmethod
    def _is_local(url: str) -> bool:
        return any(h in url for h in ("localhost", "127.0.0.1", "host.docker.internal", "0.0.0.0"))

    @property
    def embeddings_enabled(self) -> bool:
        return bool(self.embedding_model and (self.embedding_base_url or self.llm_base_url))
