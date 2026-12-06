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
    if len(g) == 1 and g in "abcd":                       # letter submitted when option text is stored
        idx = ord(g) - ord("a")
        if 0 <= idx < len(opts) and opts[idx] == c:
            return True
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
                       error: Optional[str] = None, file_path: Optional[str] = None,
                       language: Optional[str] = None) -> Lecture:
    lec = db.get(Lecture, lecture_id)
    if lec is None:
        raise ValueError(f"lecture {lecture_id} not found")
    lec.status = status
    if page_count is not None:
        lec.page_count = page_count
    if file_path is not None:
        lec.file_path = file_path
    if language is not None:
        lec.language = language
    lec.error_message = error
    db.commit()
    return lec


def get_lecture(db: Session, lecture_id: int) -> Optional[Lecture]:
    return db.get(Lecture, lecture_id)


def list_lectures(db: Session, user_id: Optional[int] = None) -> list[Lecture]:
    stmt = select(Lecture).order_by(Lecture.id.desc())
    if user_id is not None:
        stmt = stmt.where(Lecture.user_id == user_id)
    return list(db.scalars(stmt).all())


def delete_lecture(db: Session, lecture_id: int) -> bool:
    lec = db.get(Lecture, lecture_id)
    if lec is None:
        return False
    db.delete(lec)
    db.commit()
    return True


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


def list_quizzes(db: Session, lecture_id: int) -> list[dict]:
    quizzes = list(db.scalars(select(Quiz).where(Quiz.lecture_id == lecture_id).order_by(Quiz.id.desc())).all())
    out = []
    for q in quizzes:
        latest = db.scalar(select(Result).where(Result.quiz_id == q.id).order_by(Result.id.desc()).limit(1))
        out.append({
            "id": q.id,
            "quiz_id": q.id,
            "lecture_id": str(q.lecture_id),
            "title": q.title or f"Quiz #{q.id}",
            "question_count": len(q.questions),
            "created_at": q.created_at.isoformat() if q.created_at else None,
            "latest_result": {
                "result_id": latest.id,
                "score": latest.score,
                "total": latest.total,
                "percentage": latest.percentage,
                "date": latest.created_at.isoformat() if latest.created_at else None,
            } if latest else None,
        })
    return out


def get_quiz(db: Session, quiz_id: int) -> Optional[Quiz]:
    return db.get(Quiz, quiz_id)


def _correct_answer_text(q: Question) -> str:
    """Resolve letter answer ('A'..'D') to full option text for display."""
    raw = str(q.correct_answer)
    if q.type == "MCQ":
        opts = q.options or []
        c = raw.strip().lower()
        if len(c) == 1 and c in "abcd":
            idx = ord(c) - ord("a")
            if 0 <= idx < len(opts):
                return f"{raw.strip().upper()} — {opts[idx]}"
    return raw


def _wrong_questions_for(quiz: Quiz, answers_detail: dict) -> list[dict]:
    wrong: list[dict] = []
    for q in quiz.questions:
        d = answers_detail.get(str(q.id))
        if d is None or not d.get("is_correct"):
            wrong.append({
                "question_id": q.id,
                "text": q.text,
                "your_answer": d.get("answer") if d else None,
                "correct_answer": q.correct_answer,
                "correct_answer_text": _correct_answer_text(q),
                "topic": q.topic,
                "source_page": q.source_page,
                "explanation": q.explanation,
            })
    return wrong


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
            wrong.append({
                "question_id": q.id,
                "text": q.text,
                "your_answer": given,
                "correct_answer": q.correct_answer,
                "correct_answer_text": _correct_answer_text(q),
                "topic": q.topic,
                "source_page": q.source_page,
                "explanation": q.explanation,
            })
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


def get_analysis(db: Session, quiz_id: int, user_id: Optional[int] = None,
                 result_id: Optional[int] = None) -> Optional[dict]:
    """Topic-based analysis of a quiz result (specific result_id or latest)."""
    stmt = select(Result).where(Result.quiz_id == quiz_id)
    if result_id is not None:
        stmt = stmt.where(Result.id == result_id)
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
    out["quiz_id"] = quiz_id
    out["lecture_id"] = str(result.quiz.lecture_id)
    out["quiz_title"] = result.quiz.title
    out["wrong_questions"] = _wrong_questions_for(result.quiz, result.answers)
    return out


def list_history(db: Session, user_id: int) -> list[dict]:
    rows = db.execute(
        select(Result, Quiz, Lecture).join(Quiz, Result.quiz_id == Quiz.id)
        .join(Lecture, Quiz.lecture_id == Lecture.id)
        .where(Result.user_id == user_id).order_by(Result.id.desc())).all()
    return [{"result_id": r.id, "quiz_id": q.id, "quiz_title": q.title,
             "lecture_id": str(l.id), "lecture": l.title, "score": r.score,
             "total": r.total, "percentage": r.percentage, "date": r.created_at.isoformat()}
            for r, q, l in rows]
