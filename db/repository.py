"""Data-access functions used by the FastAPI backend (Member 2 calls these)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from .analysis import build_analysis
from .models import (Lecture, Question, Quiz, Result, Summary, TopicPerformance, User)

_TF = {"true": "true", "t": "true", "1": "true", "صح": "true", "صحيح": "true",
       "false": "false", "f": "false", "0": "false", "خطأ": "false", "خطا": "false", "غلط": "false"}


def _norm(v: Any) -> str:
    return "" if v is None else str(v).strip().lower()


def is_correct(q: Question, given: Any) -> bool:
    g, c = _norm(given), _norm(q.correct_answer)
    if q.type == "TF":
        return _TF.get(g, g) == _TF.get(c, c)
    if g == c:
        return True
    opts = [_norm(o) for o in (q.options or [])]          # option text submitted instead of a letter
    if len(c) == 1 and c in "abcd" and g in opts:
        return opts.index(g) == ord(c) - ord("a")
    return False


# ---------- users / lectures ----------
def get_or_create_user(db: Session, name: str, email: str) -> User:
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        user = User(name=name, email=email)
        db.add(user)
        db.commit()
    return user


def create_lecture(db: Session, user_id: int, title: str, language: str, file_path: str,
                   page_count: Optional[int] = None) -> Lecture:
    lec = Lecture(user_id=user_id, title=title, language=language, file_path=file_path,
                  page_count=page_count, status="uploaded")
    db.add(lec)
    db.commit()
    return lec


def set_lecture_status(db: Session, lecture_id: int, status: str, page_count: Optional[int] = None,
                       error: Optional[str] = None) -> Lecture:
    lec = db.get(Lecture, lecture_id)
    if lec is None:
        raise ValueError(f"lecture {lecture_id} not found")
    lec.status = status
    if page_count is not None:
        lec.page_count = page_count
    lec.error_message = error
    db.commit()
    return lec


# ---------- summaries (cached per lecture+language) ----------
def get_summary(db: Session, lecture_id: int, language: str) -> Optional[Summary]:
    return db.scalar(select(Summary).where(Summary.lecture_id == lecture_id, Summary.language == language))


def save_summary(db: Session, lecture_id: int, language: str, content: dict) -> Summary:
    s = get_summary(db, lecture_id, language)
    if s is None:
        s = Summary(lecture_id=lecture_id, language=language, content=content)
        db.add(s)
    else:
        s.content = content
    db.commit()
    return s


# ---------- quizzes ----------
def create_quiz(db: Session, lecture_id: int, questions: list[dict], title: Optional[str] = None) -> Quiz:
    quiz = Quiz(lecture_id=lecture_id, title=title)
    for i, q in enumerate(questions):
        quiz.questions.append(Question(
            position=i, type=q["type"], text=q["text"], options=q.get("options"),
            correct_answer=str(q["correct_answer"]), topic=q.get("topic") or "General",
            source_page=q.get("source_page"), explanation=q.get("explanation"),
            validated=bool(q.get("validated", False))))
    db.add(quiz)
    db.commit()
    return quiz


def submit_quiz(db: Session, quiz_id: int, user_id: int, answers: dict) -> dict:
    """answers: {question_id: given_answer}. Unanswered questions count as wrong."""
    quiz = db.get(Quiz, quiz_id)
    if quiz is None:
        raise ValueError(f"quiz {quiz_id} not found")
    answers = {str(k): v for k, v in answers.items()}
    detail: dict[str, dict] = {}
    per_topic: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    wrong: list[dict] = []
    for q in quiz.questions:
        given = answers.get(str(q.id))
        ok = given is not None and is_correct(q, given)
        detail[str(q.id)] = {"answer": given, "is_correct": ok}
        per_topic[q.topic][1] += 1
        if ok:
            per_topic[q.topic][0] += 1
        else:
            wrong.append({"question_id": q.id, "text": q.text, "your_answer": given,
                          "correct_answer": q.correct_answer, "topic": q.topic,
                          "source_page": q.source_page, "explanation": q.explanation})
    total = len(quiz.questions)
    correct = sum(1 for d in detail.values() if d["is_correct"])
    result = Result(quiz_id=quiz_id, user_id=user_id, score=correct, total=total,
                    percentage=round(100.0 * correct / total, 1) if total else 0.0, answers=detail)
    db.add(result)
    db.flush()
    for topic, (c, t) in per_topic.items():
        db.add(TopicPerformance(result_id=result.id, topic=topic, correct=c, total=t))
    db.commit()
    return {"result_id": result.id, "score": correct, "correct": correct, "wrong": total - correct,
            "total": total, "percentage": result.percentage, "wrong_questions": wrong}


def get_analysis(db: Session, quiz_id: int, user_id: Optional[int] = None) -> Optional[dict]:
    """Topic-based analysis of the latest result for a quiz."""
    stmt = select(Result).where(Result.quiz_id == quiz_id)
    if user_id is not None:
        stmt = stmt.where(Result.user_id == user_id)
    result = db.scalar(stmt.order_by(Result.id.desc()).limit(1))
    if result is None:
        return None
    pages_by_topic: dict[str, list[int]] = defaultdict(list)
    for q in result.quiz.questions:
        d = result.answers.get(str(q.id))
        if (d is None or not d["is_correct"]) and q.source_page is not None:
            pages_by_topic[q.topic].append(q.source_page)
    rows = [(t.topic, t.correct, t.total) for t in result.topics]
    out = build_analysis(result.score, result.total, rows, pages_by_topic)
    out["result_id"] = result.id
    return out


def list_history(db: Session, user_id: int) -> list[dict]:
    rows = db.execute(
        select(Result, Quiz, Lecture).join(Quiz, Result.quiz_id == Quiz.id)
        .join(Lecture, Quiz.lecture_id == Lecture.id)
        .where(Result.user_id == user_id).order_by(Result.id.desc())).all()
    return [{"result_id": r.id, "quiz_id": q.id, "lecture": l.title, "score": r.score,
             "total": r.total, "percentage": r.percentage, "date": r.created_at.isoformat()}
            for r, q, l in rows]
