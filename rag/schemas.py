"""Request / response models for the chat API (Pydantic)."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_CHARS = 1000


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    # None = answer in the language of the question.
    language: Literal["ar", "en"] | None = None
    # Optional previous turns (only the last few are used; never treated as evidence).
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The question is empty.")
        return value.strip()


class Source(BaseModel):
    page_number: int            # original PDF page (1-based)
    chunk_id: str
    content: str                # supporting passage (shortened)
    score: float                # cosine similarity, 0..1
    # Added for tables / figures / OCR; old clients can ignore them.
    content_type: str = "text"   # text | table | image_description | ocr
    table_id: str | None = None
    image_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    language: Literal["ar", "en"]
    lecture_id: str
    sources: list[Source]
    insufficient_context: bool
    # Same meaning as "not insufficient_context"; kept because the project
    # documentation's example response (section 6) uses this field.
    grounded: bool


class IndexResponse(BaseModel):
    lecture_id: str
    indexed: bool
    chunks: int
