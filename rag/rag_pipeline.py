"""The RAG pipeline: retrieve chunks, ask the LLM, validate citations."""

import logging
from functools import lru_cache

from step3_language import ARABIC_LETTERS, LATIN_LETTERS

from .config import get_settings
from .embeddings import get_embedder
from .llm_service import LLMService
from .prompt_templates import (
    INSUFFICIENT_ANSWER,
    build_system_prompt,
    build_user_message,
    format_sources,
)
from .retriever import Retriever
from .schemas import ChatResponse, Source
from .vector_store import get_vector_store

logger = logging.getLogger(__name__)

MAX_HISTORY_TURNS = 6
SNIPPET_CHARS = 300


class LectureNotIndexedError(LookupError):
    """No vectors exist for this lecture_id."""


def detect_question_language(question: str) -> str:
    """'ar' or 'en', using the letter patterns from step3_language."""
    arabic = latin = 0
    for word in question.split():
        if ARABIC_LETTERS.search(word):
            arabic += 1
        elif LATIN_LETTERS.search(word):
            latin += 1
    total = arabic + latin
    if total and arabic / total >= 0.3:
        return "ar"
    return "en"


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rstrip() + "…"


def _to_source(chunk) -> Source:
    return Source(
        page_number=chunk.page_number,
        chunk_id=chunk.chunk_id,
        content=_snippet(chunk.text),
        score=chunk.score,
        content_type=chunk.content_type,
        table_id=chunk.metadata.get("table_id"),
        image_id=chunk.metadata.get("image_id"),
    )


class RAGPipeline:
    def __init__(self, store, retriever: Retriever, llm: LLMService, settings=None):
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()

    def _insufficient(self, lecture_id: str, language: str) -> ChatResponse:
        return ChatResponse(
            answer=INSUFFICIENT_ANSWER[language],
            language=language,
            lecture_id=lecture_id,
            sources=[],
            insufficient_context=True,
            grounded=False,
        )

    def answer(
        self,
        lecture_id: str,
        question: str,
        language: str | None = None,
        history: list[dict] | None = None,
    ) -> ChatResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("The question is empty.")

        if not self.store.has_lecture(lecture_id):
            raise LectureNotIndexedError(lecture_id)

        language = language or detect_question_language(question)

        # 1. Retrieval (filtered by lecture_id inside the store).
        chunks = self.retriever.retrieve(lecture_id, question)
        if not chunks:
            # Nothing in the lecture is close to the question: answer honestly
            # and save an LLM call.
            return self._insufficient(lecture_id, language)

        # 2. Prompt: numbered sources, bounded size, short history.
        sources_text, used = format_sources(chunks, self.settings.max_context_chars)
        messages = [
            {"role": turn["role"], "content": turn["content"]}
            for turn in (history or [])[-MAX_HISTORY_TURNS:]
        ]
        messages.append({"role": "user", "content": build_user_message(question, sources_text)})

        # 3. LLM (raises LLMError subclasses; the API layer maps them to HTTP codes).
        result = self.llm.generate(build_system_prompt(language), messages)

        if result["insufficient_context"] or not result["answer"]:
            return self._insufficient(lecture_id, language)

        # 4. Citations: keep only labels that exist; pages come from metadata.
        cited, seen = [], set()
        for number in result["cited_sources"]:
            if 1 <= number <= len(used) and number not in seen:
                seen.add(number)
                cited.append(used[number - 1])
        dropped = [n for n in result["cited_sources"] if not 1 <= n <= len(used)]
        if dropped:
            logger.warning("Dropped invalid citations %s for lecture %s", dropped, lecture_id)

        if not cited:
            # The model answered from the sources but did not label them.
            # Show the passages it was given (never invented ones).
            cited = used

        return ChatResponse(
            answer=result["answer"],
            language=language,
            lecture_id=lecture_id,
            sources=[_to_source(c) for c in cited],
            insufficient_context=False,
            grounded=True,
        )


@lru_cache
def get_pipeline() -> RAGPipeline:
    store = get_vector_store()
    embedder = get_embedder()
    return RAGPipeline(store, Retriever(store, embedder), LLMService())
