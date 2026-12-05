"""SQLAlchemy 2.0 models for StudyMind AI (mirror of schema.sql)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey,
                        Integer, String, Text, UniqueConstraint)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JsonType = JSON().with_variant(JSONB, "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True)
    password_hash: Mapped[Optional[str]] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    lectures: Mapped[list["Lecture"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Lecture(Base):
    __tablename__ = "lectures"
    __table_args__ = (
        CheckConstraint("language IN ('ar','en','mixed')", name="ck_lecture_language"),
        CheckConstraint("status IN ('uploaded','processing','ready','failed')", name="ck_lecture_status"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255))
    language: Mapped[str] = mapped_column(String(5), default="en")
    file_path: Mapped[str] = mapped_column(Text)
    page_count: Mapped[Optional[int]] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(12), default="uploaded")
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    user: Mapped[User] = relationship(back_populates="lectures")
    summaries: Mapped[list["Summary"]] = relationship(back_populates="lecture", cascade="all, delete-orphan")
    quizzes: Mapped[list["Quiz"]] = relationship(back_populates="lecture", cascade="all, delete-orphan")


class Summary(Base):
    __tablename__ = "summaries"
    __table_args__ = (UniqueConstraint("lecture_id", "language", name="uq_summary_lecture_lang"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    lecture_id: Mapped[int] = mapped_column(ForeignKey("lectures.id", ondelete="CASCADE"))
    language: Mapped[str] = mapped_column(String(2))
    content: Mapped[dict] = mapped_column(JsonType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    lecture: Mapped[Lecture] = relationship(back_populates="summaries")


class Quiz(Base):
    __tablename__ = "quizzes"
    id: Mapped[int] = mapped_column(primary_key=True)
    lecture_id: Mapped[int] = mapped_column(ForeignKey("lectures.id", ondelete="CASCADE"), index=True)
    title: Mapped[Optional[str]] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    lecture: Mapped[Lecture] = relationship(back_populates="quizzes")
    questions: Mapped[list["Question"]] = relationship(
        back_populates="quiz", cascade="all, delete-orphan", order_by="Question.position")
    results: Mapped[list["Result"]] = relationship(back_populates="quiz", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"
    __table_args__ = (CheckConstraint("type IN ('MCQ','TF')", name="ck_question_type"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey("quizzes.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    type: Mapped[str] = mapped_column(String(3))
    text: Mapped[str] = mapped_column(Text)
    options: Mapped[Optional[list]] = mapped_column(JsonType)
    correct_answer: Mapped[str] = mapped_column(String(255))
    topic: Mapped[str] = mapped_column(String(255), default="General")
    source_page: Mapped[Optional[int]] = mapped_column(Integer)
    explanation: Mapped[Optional[str]] = mapped_column(Text)
    validated: Mapped[bool] = mapped_column(Boolean, default=False)
    quiz: Mapped[Quiz] = relationship(back_populates="questions")


class Result(Base):
    __tablename__ = "results"
    id: Mapped[int] = mapped_column(primary_key=True)
    quiz_id: Mapped[int] = mapped_column(ForeignKey("quizzes.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    score: Mapped[int] = mapped_column(Integer)          # correct answers
    total: Mapped[int] = mapped_column(Integer)
    percentage: Mapped[float] = mapped_column(Float)
    answers: Mapped[dict] = mapped_column(JsonType)      # {question_id: {answer, is_correct}}
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    quiz: Mapped[Quiz] = relationship(back_populates="results")
    topics: Mapped[list["TopicPerformance"]] = relationship(back_populates="result", cascade="all, delete-orphan")


class TopicPerformance(Base):
    __tablename__ = "topic_performance"
    id: Mapped[int] = mapped_column(primary_key=True)
    result_id: Mapped[int] = mapped_column(ForeignKey("results.id", ondelete="CASCADE"), index=True)
    topic: Mapped[str] = mapped_column(String(255))
    correct: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    result: Mapped[Result] = relationship(back_populates="topics")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    config: Mapped[Optional[dict]] = mapped_column(JsonType)
    metrics: Mapped[Optional[dict]] = mapped_column(JsonType)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    items: Mapped[list["EvaluationItem"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class EvaluationItem(Base):
    __tablename__ = "evaluation_items"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(String(10))    # rag | quiz | summary
    language: Mapped[Optional[str]] = mapped_column(String(2))
    ref: Mapped[Optional[str]] = mapped_column(String(100))
    payload: Mapped[dict] = mapped_column(JsonType)
    run: Mapped[EvaluationRun] = relationship(back_populates="items")
