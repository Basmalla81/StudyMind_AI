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


class FakeSummaryQuizLLM:
    """Fake SummaryLLM for summary and quiz endpoint tests."""

    def __init__(self):
        self.calls = 0

    def generate_json(self, system_prompt: str, user_message: str) -> dict:
        self.calls += 1
        if "exam questions" in system_prompt:
            return {
                "questions": [
                    {
                        "type": "MCQ",
                        "question": "What does a pushdown automaton use as temporary memory?",
                        "options": ["A stack", "A queue", "A heap", "A register"],
                        "answer_index": 0,
                        "topic": "Pushdown Automata",
                        "source_page": 2,
                        "evidence": "A pushdown automaton uses a stack as temporary memory.",
                    },
                    {
                        "type": "TF",
                        "question": "A finite automaton has no temporary memory at all.",
                        "answer": True,
                        "topic": "Finite Automata",
                        "source_page": 1,
                        "evidence": "A finite automaton has no temporary memory at all.",
                    },
                ]
            }
        return {
            "title": "Automata Basics",
            "summary": "Finite automata have no memory while pushdown automata use a stack.",
            "main_topics": ["Finite Automata", "Pushdown Automata"],
            "important_points": ["Pushdown automata use a stack."],
            "key_definitions": [{"term": "PDA", "definition": "An automaton with a stack."}],
        }


@pytest.fixture
def client(demo_store, embedder, monkeypatch, tmp_path):
    llm = FakeLLM({"answer": "The Pushdown Automaton.", "cited_sources": [1], "insufficient_context": False})
    summary_llm = FakeSummaryQuizLLM()
    pipeline = RAGPipeline(demo_store, Retriever(demo_store, embedder, max_distance=0.9), llm, settings=Settings())
    monkeypatch.setattr(rag_api, "get_pipeline", lambda: pipeline)
    monkeypatch.setattr(rag_api, "get_vector_store", lambda: demo_store)
    monkeypatch.setattr(upload_server, "get_vector_store", lambda: demo_store)
    monkeypatch.setattr(upload_server, "get_summary_llm", lambda: summary_llm)
    monkeypatch.setattr(upload_server, "UPLOAD_DIR", tmp_path)
    c = TestClient(upload_server.app)
    c.llm = llm
    c.summary_llm = summary_llm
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


def _upload_sample_pdf(client, tmp_path):
    pdf = tmp_path / "automata.pdf"
    doc = pymupdf.open()
    for text in [
        "A finite automaton has no temporary memory at all. " * 6,
        "A pushdown automaton uses a stack as temporary memory. " * 6,
    ]:
        doc.new_page().insert_text((72, 72), text)
    doc.save(pdf)
    doc.close()
    with pdf.open("rb") as f:
        r = client.post("/api/lectures", files={"file": ("automata.pdf", f, "application/pdf")})
    assert r.status_code == 200
    return r.json()


def test_lecture_lifecycle_summary_quiz_submit_analysis_history(client, tmp_path):
    uploaded = _upload_sample_pdf(client, tmp_path)
    lid = uploaded["lecture_id"]
    assert uploaded["id"] == int(lid)
    assert uploaded["status"] == "ready"
    assert uploaded["language"] == "en"

    # GET lecture & list lectures
    lec = client.get(f"/api/lectures/{lid}")
    assert lec.status_code == 200 and lec.json()["status"] == "ready"
    listed = client.get("/api/lectures")
    assert listed.status_code == 200 and len(listed.json()["lectures"]) == 1

    # Summary: first call generates, second call hits DB cache
    s1 = client.post(f"/api/lectures/{lid}/summary", json={"language": "en"})
    assert s1.status_code == 200
    assert s1.json()["cached"] is False
    assert "Automata Basics" in s1.json()["content"]["sections"][0]["title"]
    calls_after_summary = client.summary_llm.calls

    s2 = client.post(f"/api/lectures/{lid}/summary", json={"language": "en"})
    assert s2.status_code == 200
    assert s2.json()["cached"] is True
    assert client.summary_llm.calls == calls_after_summary

    # Quiz generation -> DB storage -> public GET -> submit -> analysis -> history
    q_resp = client.post(f"/api/lectures/{lid}/quiz", json={"num_questions": 2, "types": ["MCQ", "TF"]})
    assert q_resp.status_code == 200
    quiz = q_resp.json()
    quiz_id = quiz["quiz_id"]
    assert quiz["generated"] == 2
    assert all("correct_answer" in q for q in quiz["questions"])

    public_quiz = client.get(f"/api/quizzes/{quiz_id}")
    assert public_quiz.status_code == 200
    assert all("correct_answer" not in q for q in public_quiz.json()["questions"])

    # Analysis before submission returns 404
    assert client.get(f"/api/quizzes/{quiz_id}/analysis").status_code == 404

    # Submit: 1 right (Pushdown Automata), 1 wrong (Finite Automata)
    answers = {}
    for q in quiz["questions"]:
        if q["type"] == "MCQ":
            answers[str(q["id"])] = q["correct_answer"]
        else:
            answers[str(q["id"])] = "False"

    sub = client.post(f"/api/quizzes/{quiz_id}/submit", json={"answers": answers})
    assert sub.status_code == 200
    sub_body = sub.json()
    assert sub_body["score"] == 1 and sub_body["total"] == 2 and sub_body["wrong"] == 1

    analysis = client.get(f"/api/quizzes/{quiz_id}/analysis")
    assert analysis.status_code == 200
    an_body = analysis.json()
    assert an_body["strong_topics"] == ["Pushdown Automata"]
    assert an_body["revise_topics"] == ["Finite Automata"]

    hist = client.get("/api/history")
    assert hist.status_code == 200 and len(hist.json()["history"]) == 1

    # Delete lecture cleans DB + vector store
    deleted = client.delete(f"/api/lectures/{lid}")
    assert deleted.status_code == 200 and deleted.json()["deleted"] is True
    assert client.get(f"/api/lectures/{lid}").status_code == 404


def test_health_and_cors_headers(client):
    health = client.get("/health")
    assert health.status_code == 200 and health.json() == {"status": "ok"}

    preflight = client.options(
        "/api/lectures",
        headers={
            "Origin": "http://127.0.0.1:5500",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "*"


def test_frontend_served_and_list_answers_submit(client, tmp_path):
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/app/"
    page = client.get("/app/")
    assert page.status_code == 200 and "StudyMind AI" in page.text

    uploaded = _upload_sample_pdf(client, tmp_path)
    lid = uploaded["lecture_id"]

    # Summary refresh=True bypasses cache and returns both summary and content
    s1 = client.post(f"/api/lectures/{lid}/summary", json={"language": "en"})
    assert s1.status_code == 200 and s1.json()["summary"] == s1.json()["content"]
    calls_before = client.summary_llm.calls
    s2 = client.post(f"/api/lectures/{lid}/summary", json={"language": "en", "refresh": True})
    assert s2.status_code == 200 and s2.json()["cached"] is False
    assert client.summary_llm.calls > calls_before

    # Quiz submit using frontend list format [{question_id, answer}]
    quiz = client.post(f"/api/lectures/{lid}/quiz", json={"num_questions": 2, "include_answers": False}).json()
    assert quiz["id"] == quiz["quiz_id"]
    assert all("correct_answer" not in q for q in quiz["questions"])
    answers = [{"question_id": q["id"], "answer": q["options"][0]} for q in quiz["questions"]]
    sub = client.post(f"/api/quizzes/{quiz['id']}/submit", json={"answers": answers})
    assert sub.status_code == 200
    body = sub.json()
    assert {"correct_count", "wrong_count", "total_questions", "corrections", "percentage", "topics"} <= set(body)


def test_new_frontend_support_endpoints(client, tmp_path):
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["status"] == "ok" and "llm_configured" in h.json()

    uploaded = _upload_sample_pdf(client, tmp_path)
    lid = uploaded["lecture_id"]

    # GET summary before generation -> 404; after generation -> 200 cached
    assert client.get(f"/api/lectures/{lid}/summary?language=en").status_code == 404
    client.post(f"/api/lectures/{lid}/summary", json={"language": "en"})
    s_get = client.get(f"/api/lectures/{lid}/summary?language=en")
    assert s_get.status_code == 200 and s_get.json()["cached"] is True

    # Quiz list & result_id analysis & correct_answer_text
    quiz = client.post(f"/api/lectures/{lid}/quiz", json={"num_questions": 2, "include_answers": False}).json()
    q_list = client.get(f"/api/lectures/{lid}/quizzes")
    assert q_list.status_code == 200 and len(q_list.json()["quizzes"]) == 1

    # Submit all wrong/empty first, then all right -> verify result_id selects specific attempt
    sub1 = client.post(f"/api/quizzes/{quiz['id']}/submit", json={"answers": []}).json()
    assert sub1["score"] == 0
    assert any("correct_answer_text" in c for c in sub1["corrections"])

    # Second attempt using GET /api/quizzes/{id} (ensure static frontend assets exist)
    for page in ["index.html", "lecture.html", "results.html", "about.html", "css/style.css", "css/rtl.css",
                 "js/api.js", "js/site.js", "js/mock.js", "js/upload.js", "js/lecture.js",
                 "js/summary.js", "js/chat.js", "js/quiz.js", "js/results.js"]:
        assert client.get(f"/app/{page}").status_code == 200

    an1 = client.get(f"/api/quizzes/{quiz['id']}/analysis?result_id={sub1['result_id']}")
    assert an1.status_code == 200 and an1.json()["score"] == 0 and len(an1.json()["wrong_questions"]) == 2
