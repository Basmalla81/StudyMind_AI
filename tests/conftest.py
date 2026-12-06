"""Shared test fixtures."""

import hashlib
import json
import math
import re
from pathlib import Path

import pytest

from rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
DIM = 4096   # wide enough that unrelated words rarely collide in the same bucket
WORD = re.compile(r"\w+", re.UNICODE)


class FakeEmbedder:
    """Words -> hashed counts -> unit vector. Shared words = similar vectors."""

    model_name = "fake-hash-embedder"
    dimension = DIM

    def _vector(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot embed empty or non-text input.")
        v = [0.0] * DIM
        for word in WORD.findall(text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        if not texts:
            raise ValueError("empty")
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """Records calls; returns a canned reply or raises a canned error."""

    def __init__(self, reply=None, error=None):
        self.reply = reply or {"answer": "A stack.", "cited_sources": [1], "insufficient_context": False}
        self.error = error
        self.calls = []

    def generate(self, system_prompt, messages):
        self.calls.append((system_prompt, messages))
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def demo_chunks():
    with (ROOT / "demo_chunks.json").open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path, embedder):
    return VectorStore(str(tmp_path / "chroma"), embedder)


@pytest.fixture
def demo_store(store, demo_chunks):
    store.index_lecture(demo_chunks)
    return store


def make_chunks(lecture_id: str, texts_by_page: dict[int, str]) -> list[dict]:
    """Small helper to build chunks in the same format as step_chunk.build_chunks."""
    return [
        {
            "chunk_id": f"{lecture_id}_{i:04d}",
            "lecture_id": lecture_id,
            "page_number": page,
            "language": "English",
            "text": text,
            "word_count": len(text.split()),
        }
        for i, (page, text) in enumerate(texts_by_page.items(), start=1)
    ]


@pytest.fixture(autouse=True)
def isolated_multimodal_settings(tmp_path, monkeypatch):
    """Tests use a temp assets folder and no real vision model."""
    import step_multimodal
    from rag.config import Settings

    settings = Settings(assets_dir=str(tmp_path / "assets"), vision_enabled=False)
    monkeypatch.setattr(step_multimodal, "get_settings", lambda: settings)
    return settings


@pytest.fixture(autouse=True)
def isolated_test_db():
    """Every API test gets a fresh in-memory SQLite DB with all tables created."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from db.database import get_db
    from db.models import Base
    import upload_server

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    upload_server.app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestingSessionLocal
    finally:
        upload_server.app.dependency_overrides.pop(get_db, None)
        engine.dispose()
