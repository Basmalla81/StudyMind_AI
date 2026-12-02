"""Index demo_chunks.json as lecture "demo" to try the chat without uploading a PDF."""

from _common import load_json

from rag.vector_store import get_vector_store

chunks = load_json("demo_chunks.json")
count = get_vector_store().index_lecture(chunks, lecture_title="Computational Models (demo)")
print(f"Indexed {count} chunks for lecture 'demo'.")
