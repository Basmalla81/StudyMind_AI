"""Shared helpers for the scripts (run them from the project root)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_json(relative_path: str):
    with (ROOT / relative_path).open(encoding="utf-8") as f:
        return json.load(f)


def temp_store(chunks: list[dict], persist_dir: str):
    """Index chunks into a throw-away Chroma folder (never touches chroma_db/)."""
    from rag.embeddings import get_embedder
    from rag.vector_store import VectorStore

    embedder = get_embedder()
    store = VectorStore(persist_dir, embedder, collection_name="scratch")
    store.index_lecture(chunks)
    return store, embedder
