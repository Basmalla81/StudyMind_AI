from contextlib import asynccontextmanager
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Literal

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from db import repository as repo
from db.database import get_db, init_db
from processing import LectureProcessingError, process_lecture
from rag import vision_jobs
from rag.api import index_chunks, router as rag_router
from rag.config import get_settings
from rag.embeddings import EmbeddingError
from rag.llm_service import LLMAuthError, LLMConfigError, LLMError, LLMTimeoutError
from rag.vector_store import VectorStoreError, get_vector_store
from step1_extract import extract_pages
from step2_clean import build_clean_pages
from step3_language import add_language, detect_document_language
from step_chunk import build_chunks
from step_images import remove_lecture_assets
import step_multimodal
from step_multimodal import build_extra_chunks, count_by_type, take_pending_figures
from summarization_quiz.quiz_generator import generate_quiz, to_db_questions
from summarization_quiz.summarizer import SummaryLLM, summarize_lecture

logger = logging.getLogger(__name__)

# ============================================================
# Settings
# ============================================================

UPLOAD_DIR = Path(get_settings().upload_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

MAX_SIZE_MB = 50
DEFAULT_USER_NAME = "Default Student"
DEFAULT_USER_EMAIL = "student@studymind.local"

_LANG_TO_DB = {
    "Arabic": "ar",
    "English": "en",
    "Mixed": "mixed",
    "Unknown": "en",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="StudyMind AI - Backend API", lifespan=lifespan)

_cors_raw = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag_router)


def get_summary_llm() -> SummaryLLM:
    """Factory for SummaryLLM (monkeypatched in tests)."""
    return SummaryLLM()


# ============================================================
# Request schemas
# ============================================================

class SummaryRequest(BaseModel):
    language: Literal["en", "ar"] | None = None
    refresh: bool = False


class QuizCreateRequest(BaseModel):
    language: Literal["en", "ar"] | None = None
    num_questions: int = Field(10, ge=1, le=30)
    types: list[str] | None = None
    title: str | None = Field(default=None, max_length=255)
    include_answers: bool = True


class AnswerIn(BaseModel):
    question_id: int
    answer: str | None = Field(default=None, max_length=2000)


class QuizSubmitRequest(BaseModel):
    user_id: int | None = None
    user_email: str | None = None
    user_name: str | None = None
    answers: dict[str, str] | list[AnswerIn] = Field(default_factory=dict)


# ============================================================
# Helpers
# ============================================================

def _parse_lecture_id(lecture_id: str) -> int:
    if not lecture_id.isdigit():
        raise HTTPException(status_code=404, detail="Lecture not found.")
    return int(lecture_id)


def _get_lecture_or_404(db: Session, lecture_id: str):
    lec = repo.get_lecture(db, _parse_lecture_id(lecture_id))
    if lec is None:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    return lec


def _resolve_pdf_path(lecture) -> Path:
    candidates = [
        Path(lecture.file_path),
        UPLOAD_DIR / f"{lecture.id}.pdf",
        Path(get_settings().upload_dir) / f"{lecture.id}.pdf",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise HTTPException(status_code=404, detail="Lecture PDF file not found.")


def _extract_pages_for_lecture(lecture) -> list[dict]:
    if lecture.status != "ready":
        raise HTTPException(
            status_code=409,
            detail=f"Lecture is not ready (current status: {lecture.status}).",
        )
    pdf_path = _resolve_pdf_path(lecture)
    try:
        return process_lecture(str(pdf_path), str(lecture.id), include_extras=False)["pages"]
    except LectureProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def _default_gen_language(lecture) -> str:
    return "ar" if lecture.language == "ar" else "en"


def _run_llm(fn):
    try:
        return fn()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except LLMTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    except (LLMConfigError, LLMAuthError) as error:
        logger.error("LLM configuration problem: %s", error)
        raise HTTPException(
            status_code=503,
            detail="The language model service is not available right now (LLM configuration).",
        ) from error
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


def _serialize_lecture(lec) -> dict:
    return {
        "id": lec.id,
        "lecture_id": str(lec.id),
        "user_id": lec.user_id,
        "title": lec.title,
        "language": lec.language,
        "page_count": lec.page_count,
        "status": lec.status,
        "error_message": lec.error_message,
        "created_at": lec.created_at.isoformat() if lec.created_at else None,
    }


def _serialize_question(q, include_answers: bool) -> dict:
    item = {
        "id": q.id,
        "position": q.position,
        "type": q.type,
        "text": q.text,
        "options": q.options if q.type == "MCQ" else ["True", "False"],
        "topic": q.topic,
        "source_page": q.source_page,
        "validated": q.validated,
    }
    if include_answers:
        item["correct_answer"] = q.correct_answer
        item["explanation"] = q.explanation
    return item


# ============================================================
# 1. Simple upload page  ->  http://127.0.0.1:8000
# ============================================================

UPLOAD_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StudyMind - Upload lecture</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px;
           margin: 40px auto; padding: 0 16px; line-height: 1.5; }
    button { padding: 8px 16px; font-size: 1rem; cursor: pointer; }
    pre { background: #f2f2f2; padding: 12px; overflow-x: auto;
          white-space: pre-wrap; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>Upload a lecture</h1>
  <p>Choose a PDF from your computer.</p>

  <input type="file" id="file" accept="application/pdf">
  <button id="send">Upload</button>

  <p id="status"></p>
  <pre id="result" hidden></pre>

  <script>
    const status = document.getElementById("status");
    const result = document.getElementById("result");

    document.getElementById("send").addEventListener("click", async () => {
      const file = document.getElementById("file").files[0];
      if (!file) {
        status.textContent = "Choose a PDF first.";
        return;
      }

      const formData = new FormData();
      formData.append("file", file);

      status.textContent = "Processing...";
      result.hidden = true;

      const response = await fetch("/api/lectures", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (response.ok) {
        status.textContent = "Done.";
        result.textContent = JSON.stringify(data, null, 2);
      } else {
        status.textContent = "Upload failed.";
        result.textContent = data.detail;
      }
      result.hidden = false;
    });
  </script>
</body>
</html>
"""


@app.get("/", include_in_schema=False)
def home():
    if FRONTEND_DIR.is_dir():
        return RedirectResponse(url="/app/")
    return HTMLResponse(UPLOAD_PAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/health")
def api_health(db: Session = Depends(get_db)):
    storage_ok = True
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
    except Exception:
        storage_ok = False
    return {
        "status": "ok" if storage_ok else "degraded",
        "storage": "ok" if storage_ok else "error",
        "storage_type": "sqlite" if db.bind and str(db.bind.url).startswith("sqlite") else "postgresql",
        "llm_configured": bool(get_settings().llm_api_key),
    }


# ============================================================
# 2. Lecture upload, status, listing & deletion
# ============================================================

@app.post("/api/lectures")
def upload_lecture(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    user_name: str = Form(DEFAULT_USER_NAME),
    user_email: str = Form(DEFAULT_USER_EMAIL),
    db: Session = Depends(get_db),
):
    """Receive a PDF, persist it in DB, extract -> clean -> language, and index in ChromaDB."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = UPLOAD_DIR / f"tmp_{uuid.uuid4().hex}.pdf"
    with temp_path.open("wb") as output:
        shutil.copyfileobj(file.file, output)

    with temp_path.open("rb") as saved:
        looks_like_pdf = saved.read(5).startswith(b"%PDF")
    too_big = temp_path.stat().st_size > MAX_SIZE_MB * 1024 * 1024

    if not looks_like_pdf or too_big:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"The file must be a valid PDF under {MAX_SIZE_MB} MB.",
        )

    lecture_title = (title or Path(file.filename or "Untitled").stem or "Untitled")[:255]
    user = repo.get_or_create_user(db, user_name, user_email)
    lecture = repo.create_lecture(
        db,
        user_id=user.id,
        title=lecture_title,
        language="en",
        file_path=str(temp_path),
    )
    lecture_id = str(lecture.id)
    saved_path = UPLOAD_DIR / f"{lecture_id}.pdf"
    temp_path.replace(saved_path)
    repo.set_lecture_status(db, lecture.id, "processing", file_path=str(saved_path))

    try:
        pages = build_clean_pages(extract_pages(str(saved_path)))
    except Exception as error:
        saved_path.unlink(missing_ok=True)
        repo.set_lecture_status(db, lecture.id, "failed", error=str(error)[:500])
        logger.warning("PDF processing failed for lecture %s: %r", lecture_id, error)
        raise HTTPException(
            status_code=400,
            detail="Could not read the PDF. It may be corrupted or password-protected.",
        )

    pages = add_language(pages)
    empty_pages = [p["page_number"] for p in pages if not p["cleaned_text"].strip()]

    if not pages or len(empty_pages) == len(pages):
        saved_path.unlink(missing_ok=True)
        msg = "No extractable text found. This looks like a scanned PDF."
        repo.set_lecture_status(db, lecture.id, "failed", page_count=len(pages), error=msg)
        raise HTTPException(status_code=422, detail=msg)

    detected_language = detect_document_language(pages)
    db_language = _LANG_TO_DB.get(detected_language, "en")
    lecture = repo.set_lecture_status(
        db,
        lecture.id,
        "ready",
        page_count=len(pages),
        file_path=str(saved_path),
        language=db_language,
    )

    # Index for the chatbot; a failure here does not fail the upload.
    try:
        chunks = build_chunks(pages, lecture_id=lecture_id)
        settings = step_multimodal.current_settings()
        extra_chunks, multimodal = build_extra_chunks(
            str(saved_path),
            lecture_id,
            defer_vision=step_multimodal.vision_deferred(settings),
        )
        chunks += extra_chunks
        pending = take_pending_figures(multimodal)
        rag_index = {
            "indexed": True,
            "chunks": index_chunks(chunks, lecture_title=lecture_title[:200]),
            "content_types": count_by_type(chunks),
            "multimodal": multimodal,
        }
        if pending:
            multimodal["images"]["vision"]["job"] = vision_jobs.schedule(
                lecture_id, pending, settings=settings
            )
    except Exception as error:
        logger.warning("RAG indexing failed for lecture %s: %r", lecture_id, error)
        rag_index = {"indexed": False, "error": "The lecture could not be indexed for the chatbot."}

    return {
        "id": lecture.id,
        "lecture_id": lecture_id,
        "title": lecture.title,
        "filename": file.filename,
        "page_count": len(pages),
        "language": db_language,
        "detected_language": detected_language,
        "status": lecture.status,
        "empty_pages": empty_pages,
        "pages": [
            {
                "page_number": p["page_number"],
                "language": p["language"],
                "characters": len(p["cleaned_text"]),
                "preview": p["cleaned_text"][:150],
            }
            for p in pages
        ],
        "rag_index": rag_index,
    }


@app.get("/api/lectures")
def list_lectures(
    user_email: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    user_id = None
    if user_email:
        user = repo.get_or_create_user(db, DEFAULT_USER_NAME, user_email)
        user_id = user.id
    lectures = repo.list_lectures(db, user_id=user_id)[:limit]
    return {"lectures": [_serialize_lecture(lec) for lec in lectures]}


@app.get("/api/lectures/{lecture_id}")
def get_lecture(lecture_id: str, db: Session = Depends(get_db)):
    return _serialize_lecture(_get_lecture_or_404(db, lecture_id))


@app.delete("/api/lectures/{lecture_id}")
def delete_lecture(lecture_id: str, db: Session = Depends(get_db)):
    lec = _get_lecture_or_404(db, lecture_id)
    pdf_path = Path(lec.file_path)
    repo.delete_lecture(db, lec.id)

    vision_jobs.cancel(str(lec.id))
    remove_lecture_assets(get_settings().assets_dir, str(lec.id))
    try:
        get_vector_store().delete_lecture(str(lec.id))
    except (EmbeddingError, VectorStoreError) as error:
        logger.warning("Vector cleanup skipped for lecture %s: %r", lec.id, error)
    pdf_path.unlink(missing_ok=True)
    (UPLOAD_DIR / f"{lec.id}.pdf").unlink(missing_ok=True)
    return {"id": lec.id, "lecture_id": str(lec.id), "deleted": True}


# ============================================================
# 3. Summarization (DB-cached per lecture + language)
# ============================================================

@app.get("/api/lectures/{lecture_id}/summary")
def get_cached_summary(
    lecture_id: str,
    language: Literal["en", "ar"] | None = Query(None),
    db: Session = Depends(get_db),
):
    lecture = _get_lecture_or_404(db, lecture_id)
    lang = language or _default_gen_language(lecture)
    cached = repo.get_summary(db, lecture.id, lang)
    if cached is None:
        raise HTTPException(status_code=404, detail="No saved summary yet.")
    return {
        "lecture_id": str(lecture.id),
        "language": lang,
        "cached": True,
        "content": cached.content,
        "summary": cached.content,
    }


@app.post("/api/lectures/{lecture_id}/summary")
def create_or_get_summary(
    lecture_id: str,
    body: SummaryRequest = Body(default_factory=SummaryRequest),
    db: Session = Depends(get_db),
):
    lecture = _get_lecture_or_404(db, lecture_id)
    lang = body.language or _default_gen_language(lecture)

    if not body.refresh:
        cached = repo.get_summary(db, lecture.id, lang)
        if cached is not None:
            return {
                "lecture_id": str(lecture.id),
                "language": lang,
                "cached": True,
                "content": cached.content,
                "summary": cached.content,
            }

    pages = _extract_pages_for_lecture(lecture)
    content = _run_llm(lambda: summarize_lecture(pages, language=lang, llm=get_summary_llm()))
    repo.save_summary(db, lecture.id, lang, content)
    return {
        "lecture_id": str(lecture.id),
        "language": lang,
        "cached": False,
        "content": content,
        "summary": content,
    }


# ============================================================
# 4. Quiz generation, submission & performance analysis
# ============================================================

@app.post("/api/lectures/{lecture_id}/quiz")
def create_quiz(
    lecture_id: str,
    body: QuizCreateRequest = Body(default_factory=QuizCreateRequest),
    db: Session = Depends(get_db),
):
    lecture = _get_lecture_or_404(db, lecture_id)
    lang = body.language or _default_gen_language(lecture)
    pages = _extract_pages_for_lecture(lecture)

    generated = _run_llm(
        lambda: generate_quiz(
            pages,
            language=lang,
            num_questions=body.num_questions,
            llm=get_summary_llm(),
            types=body.types,
        )
    )
    db_questions = to_db_questions(generated["questions"])
    quiz_title = body.title or f"{lecture.title} Quiz"
    quiz = repo.create_quiz(db, lecture.id, db_questions, title=quiz_title)

    return {
        "id": quiz.id,
        "quiz_id": quiz.id,
        "lecture_id": str(lecture.id),
        "title": quiz.title,
        "language": lang,
        "requested": generated["requested"],
        "generated": len(quiz.questions),
        "rejected": generated["rejected"],
        "questions": [_serialize_question(q, body.include_answers) for q in quiz.questions],
    }


@app.get("/api/lectures/{lecture_id}/quizzes")
def list_lecture_quizzes(lecture_id: str, db: Session = Depends(get_db)):
    lecture = _get_lecture_or_404(db, lecture_id)
    return {"lecture_id": str(lecture.id), "quizzes": repo.list_quizzes(db, lecture.id)}


@app.get("/api/quizzes/{quiz_id}")
def get_quiz(
    quiz_id: int,
    include_answers: bool = Query(False),
    db: Session = Depends(get_db),
):
    quiz = repo.get_quiz(db, quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")
    return {
        "id": quiz.id,
        "quiz_id": quiz.id,
        "lecture_id": str(quiz.lecture_id),
        "title": quiz.title,
        "questions": [_serialize_question(q, include_answers) for q in quiz.questions],
    }


@app.post("/api/quizzes/{quiz_id}/submit")
def submit_quiz(
    quiz_id: int,
    body: QuizSubmitRequest,
    db: Session = Depends(get_db),
):
    quiz = repo.get_quiz(db, quiz_id)
    if quiz is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")

    if body.user_id is not None:
        user_id = body.user_id
    elif body.user_email:
        user_id = repo.get_or_create_user(
            db, body.user_name or DEFAULT_USER_NAME, body.user_email
        ).id
    else:
        user_id = quiz.lecture.user_id

    if isinstance(body.answers, list):
        answers_map = {str(a.question_id): a.answer for a in body.answers if a.answer is not None}
    else:
        answers_map = body.answers

    try:
        res = repo.submit_quiz(db, quiz_id, user_id, answers_map)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    analysis = repo.get_analysis(db, quiz_id, user_id=user_id, result_id=res["result_id"])
    return {
        **res,
        "quiz_id": quiz_id,
        "correct_count": res["correct"],
        "wrong_count": res["wrong"],
        "total_questions": res["total"],
        "corrections": res["wrong_questions"],
        "topics": analysis["topics"] if analysis else [],
        "strong_topics": analysis["strong_topics"] if analysis else [],
        "revise_topics": analysis["revise_topics"] if analysis else [],
    }


@app.get("/api/quizzes/{quiz_id}/analysis")
def quiz_analysis(
    quiz_id: int,
    result_id: int | None = Query(None),
    user_id: int | None = Query(None),
    db: Session = Depends(get_db),
):
    if repo.get_quiz(db, quiz_id) is None:
        raise HTTPException(status_code=404, detail="Quiz not found.")
    result = repo.get_analysis(db, quiz_id, user_id=user_id, result_id=result_id)
    if result is None:
        raise HTTPException(status_code=404, detail="This quiz has not been submitted yet.")
    return result


@app.get("/api/history")
def list_history(
    user_id: int | None = Query(None),
    user_email: str | None = Query(None),
    db: Session = Depends(get_db),
):
    if user_id is None:
        email = user_email or DEFAULT_USER_EMAIL
        user_id = repo.get_or_create_user(db, DEFAULT_USER_NAME, email).id
    return {"user_id": user_id, "history": repo.list_history(db, user_id)}


if FRONTEND_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
