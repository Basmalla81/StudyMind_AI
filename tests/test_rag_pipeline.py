"""Pipeline tests. The LLM is mocked (FakeLLM); no real model call happens here."""

import pytest

from rag.config import Settings
from rag.llm_service import LLMAuthError, LLMTimeoutError, parse_llm_json
from rag.prompt_templates import INSUFFICIENT_ANSWER
from rag.rag_pipeline import LectureNotIndexedError, RAGPipeline, detect_question_language
from rag.retriever import Retriever

from conftest import FakeLLM

QUESTION = "Which automaton uses a Stack with Push and Pop?"


def make_pipeline(store, embedder, llm, max_distance=0.9):
    return RAGPipeline(store, Retriever(store, embedder, top_k=5, max_distance=max_distance),
                       llm, settings=Settings())


def test_answer_with_citations_from_metadata(demo_store, embedder):
    llm = FakeLLM({"answer": "The Pushdown Automaton.", "cited_sources": [1], "insufficient_context": False})
    r = make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION)

    assert r.answer == "The Pushdown Automaton."
    assert not r.insufficient_context and r.grounded
    assert r.sources[0].chunk_id == "demo_0018"
    assert r.sources[0].page_number == 19        # from Chroma metadata, not the LLM
    assert "Pushdown" in r.sources[0].content


def test_prompt_contains_only_retrieved_context(demo_store, embedder):
    llm = FakeLLM()
    make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION)
    system, messages = llm.calls[0]
    user = messages[-1]["content"]
    assert "[S1] (page 19)" in user
    assert "Today is Saturday" not in user       # unrelated chunk not sent
    assert "Use ONLY the information in the SOURCES" in system


def test_insufficient_context_skips_llm(demo_store, embedder):
    llm = FakeLLM()
    r = make_pipeline(demo_store, embedder, llm).answer("demo", "chocolate cake recipe")
    assert r.insufficient_context and not r.grounded
    assert r.sources == []
    assert r.answer == INSUFFICIENT_ANSWER["en"]
    assert llm.calls == []                        # no tokens spent


def test_llm_says_insufficient(demo_store, embedder):
    llm = FakeLLM({"answer": "whatever", "cited_sources": [1], "insufficient_context": True})
    r = make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION)
    assert r.insufficient_context and r.sources == []


def test_fabricated_citations_are_dropped(demo_store, embedder):
    llm = FakeLLM({"answer": "Stack.", "cited_sources": [9, 1, 1, 0], "insufficient_context": False})
    r = make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION)
    assert [s.chunk_id for s in r.sources] == ["demo_0018"]   # [S9] and [S0] removed, no duplicate


def test_no_valid_citation_falls_back_to_given_passages(demo_store, embedder):
    llm = FakeLLM({"answer": "Stack.", "cited_sources": [42], "insufficient_context": False})
    r = make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION)
    retrieved = {c.chunk_id for c in Retriever(demo_store, embedder, max_distance=0.9).retrieve("demo", QUESTION)}
    assert r.sources and {s.chunk_id for s in r.sources} <= retrieved


def test_arabic_question_gets_arabic_answer_language(demo_store, embedder):
    llm = FakeLLM()
    r = make_pipeline(demo_store, embedder, llm, max_distance=0.95).answer(
        "demo", "ماذا يحدث بعد مرور وحدة زمن من زمن المعالجة")
    assert r.language == "ar"
    assert "Write the answer in Arabic" in llm.calls[0][0]


def test_explicit_language_overrides_detection(demo_store, embedder):
    r = make_pipeline(demo_store, embedder, FakeLLM()).answer("demo", QUESTION, language="ar")
    assert r.language == "ar"


def test_history_is_limited_and_kept_before_question(demo_store, embedder):
    llm = FakeLLM()
    history = [{"role": "user", "content": f"q{i}"} for i in range(10)]
    make_pipeline(demo_store, embedder, llm).answer("demo", QUESTION, history=history)
    messages = llm.calls[0][1]
    assert len(messages) == 7                     # 6 history turns + the question
    assert "SOURCES" in messages[-1]["content"]


@pytest.mark.parametrize("error", [LLMTimeoutError("slow"), LLMAuthError("bad key")])
def test_llm_failures_propagate_as_llm_errors(demo_store, embedder, error):
    with pytest.raises(type(error)):
        make_pipeline(demo_store, embedder, FakeLLM(error=error)).answer("demo", QUESTION)


def test_unknown_lecture_and_empty_question(demo_store, embedder):
    p = make_pipeline(demo_store, embedder, FakeLLM())
    with pytest.raises(LectureNotIndexedError):
        p.answer("missing", QUESTION)
    with pytest.raises(ValueError):
        p.answer("demo", "   ")


@pytest.mark.parametrize("text,lang", [
    ("What is a DFA?", "en"),
    ("ما هو الـ DFA؟", "ar"),
    ("ما الفرق بين supervised و unsupervised learning؟", "ar"),
    ("12345 ???", "en"),
    ("What does the word الحالة mean in this lecture slide?", "en"),
])
def test_detect_question_language(text, lang):
    assert detect_question_language(text) == lang


def test_parse_llm_json_variants():
    raw = '```json\n{"answer": "x", "cited_sources": ["S2", "[S3]", 1], "insufficient_context": false}\n```'
    assert parse_llm_json(raw) == {"answer": "x", "cited_sources": [2, 3, 1], "insufficient_context": False}
    with pytest.raises(ValueError):
        parse_llm_json("no json here")
