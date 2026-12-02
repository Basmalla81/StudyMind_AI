"""API tests with FastAPI's TestClient. Vector store and LLM are fakes."""

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

import rag.api as rag_api
import upload_server
from rag.config import Settings
from rag.llm_service import LLMConfigError, LLMService, LLMTimeoutError
from rag.rag_pipeline import RAGPipeline
from rag.retriever import Retriever

from conftest import FakeLLM


@pytest.fixture
def client(demo_store, embedder, monkeypatch, tmp_path):
    llm = FakeLLM({"answer": "The Pushdown Automaton.", "cited_sources": [1], "insufficient_context": False})
    pipeline = RAGPipeline(demo_store, Retriever(demo_store, embedder, max_distance=0.9), llm, settings=Settings())
    monkeypatch.setattr(rag_api, "get_pipeline", lambda: pipeline)
    monkeypatch.setattr(rag_api, "get_vector_store", lambda: demo_store)
    monkeypatch.setattr(upload_server, "UPLOAD_DIR", tmp_path)
    c = TestClient(upload_server.app)
    c.llm = llm
    return c


def test_chat_success(client):
    r = client.post("/api/lectures/demo/chat", json={"question": "Which automaton uses a Stack with Push and Pop?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"][0]["page_number"] == 19
    assert body["lecture_id"] == "demo" and body["grounded"] is True
    assert set(body) == {"answer", "language", "lecture_id", "sources", "insufficient_context", "grounded"}


def test_chat_insufficient_context_is_200(client):
    r = client.post("/api/lectures/demo/chat", json={"question": "chocolate cake recipe"})
    assert r.status_code == 200 and r.json()["insufficient_context"] is True


def test_chat_unknown_lecture_404(client):
    assert client.post("/api/lectures/unknown/chat", json={"question": "x y"}).status_code == 404


@pytest.mark.parametrize("lecture_id", ["..%2F..%2Fetc", "bad.id", "a" * 65])
def test_invalid_lecture_id_rejected(client, lecture_id):
    r = client.post(f"/api/lectures/{lecture_id}/chat", json={"question": "hello"})
    assert r.status_code in (404, 422)


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 1001},
                                  {"question": "ok", "language": "fr"}])
def test_invalid_question_422(client, body):
    assert client.post("/api/lectures/demo/chat", json=body).status_code == 422


@pytest.mark.parametrize("error,status", [(LLMTimeoutError("slow"), 504), (LLMConfigError("no key"), 503)])
def test_llm_errors_map_to_http(client, error, status):
    client.llm.error = error
    r = client.post("/api/lectures/demo/chat", json={"question": "Which automaton uses a Stack?"})
    assert r.status_code == status
    assert "test-key" not in r.text            # secrets never leak into responses


def test_delete_index(client, demo_store):
    assert client.delete("/api/lectures/demo/index").status_code == 200
    assert demo_store.count("demo") == 0
    assert client.delete("/api/lectures/demo/index").status_code == 404


def test_upload_indexes_lecture(client, demo_store, tmp_path, monkeypatch):
    pdf = tmp_path / "lecture.pdf"
    doc = pymupdf.open()
    for text in ["A finite automaton has no temporary memory at all.",
                 "A pushdown automaton uses a stack as temporary memory."]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(pdf)
    doc.close()

    with pdf.open("rb") as f:
        r = client.post("/api/lectures", files={"file": ("lecture.pdf", f, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert body["rag_index"]["indexed"] is True and body["rag_index"]["chunks"] == 2
    assert body["rag_index"]["content_types"] == {"text": 2}   # no tables / figures here
    assert body["page_count"] == 2                      # existing fields unchanged
    assert demo_store.count(body["lecture_id"]) == 2

    # Re-index the uploaded file through the API: still 2 chunks, no duplicates.
    monkeypatch.setattr(rag_api, "get_settings", lambda: Settings(upload_dir=str(tmp_path)))
    r2 = client.post(f"/api/lectures/{body['lecture_id']}/index")
    assert r2.status_code == 200 and r2.json()["chunks"] == 2
    assert demo_store.count(body["lecture_id"]) == 2


def test_reindex_missing_pdf_404(client):
    assert client.post("/api/lectures/doesnotexist/index").status_code == 404


def test_llm_service_maps_http_errors():
    """LLMService against a fake HTTP transport (no network)."""
    def handler(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(401, json={"error": "bad key"})

    service = LLMService(Settings(llm_api_key="test-key"), http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    from rag.llm_service import LLMAuthError
    with pytest.raises(LLMAuthError):
        service.generate("sys", [{"role": "user", "content": "hi"}])


def test_llm_service_retries_once_honoring_retry_after(monkeypatch):
    import rag.llm_service as llm_mod
    waits = []
    monkeypatch.setattr(llm_mod.time, "sleep", waits.append)
    replies = iter([
        httpx.Response(429, headers={"retry-after": "3"}, json={}),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": "ok", "cited_sources": [], "insufficient_context": false}'}}]}),
    ])
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(replies)))
    assert LLMService(Settings(llm_api_key="k"), http_client=client).generate("s", [])["answer"] == "ok"
    assert waits == [3.0]

    always_429 = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(429, headers={"retry-after": "999"}, json={})))
    from rag.llm_service import LLMUpstreamError
    with pytest.raises(LLMUpstreamError):
        LLMService(Settings(llm_api_key="k"), http_client=always_429).generate("s", [])
    assert waits[-1] == llm_mod.MAX_RETRY_WAIT


def test_llm_service_parses_success_and_requires_key():
    def handler(request):
        content = '{"answer": "ok", "cited_sources": [1], "insufficient_context": false}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert LLMService(Settings(llm_api_key="k"), http_client=client).generate("s", [])["answer"] == "ok"
    with pytest.raises(LLMConfigError):
        LLMService(Settings(llm_api_key=""), http_client=client).generate("s", [])
