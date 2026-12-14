import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.rag.kb import KnowledgeBase  # noqa: E402


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase(ROOT / "knowledge")


@pytest.fixture()
def offline_settings(tmp_path) -> Settings:
    s = Settings()
    s.upload_dir = tmp_path / "uploads"
    s.cache_dir = tmp_path / "cache"
    return s
