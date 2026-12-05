# StudyMind AI - Database module: guide for the backend (Member 2)

This folder is a ready-made database layer. You only call functions from `db/repository.py`; you do not write SQL.

## 1. Install
```bash
python -m pip install -r requirements.txt
```

## 2. Point it at your PostgreSQL
Copy `.env.example` to `.env` and set `DATABASE_URL` (format: `postgresql+psycopg2://USER:PASSWORD@HOST:5432/DBNAME`).
Create an empty database first (e.g. `createdb studymind`). Without `DATABASE_URL` it tries `postgres:postgres@localhost`.

## 3. Create the tables (pick one)
- **Recommended:** `python -c "from db.database import init_db; init_db()"`  (creates all 9 tables from the models; safe to run twice)
- Alternative: `psql studymind -f db/schema.sql`

## 4. Check that everything works (1 command)
```bash
python check_setup.py
```
Expected last line: `ALL CHECKS PASSED - the database part works.` It uses a throw-away user and deletes its own data.
Optional unit tests: `python -m pytest -q` (runs on in-memory SQLite, no server needed).

## 5. Which function does each endpoint call
All functions take a SQLAlchemy `Session` (`db`) first. Use `Depends(get_db)` from `db/database.py`.

| Endpoint | Call | Returns |
|---|---|---|
| POST /api/lectures | `get_or_create_user(db, name, email)`, then `create_lecture(db, user_id, title, language, file_path, page_count=None)` | ORM object (use `.id`) |
| (during processing) | `set_lecture_status(db, lecture_id, "processing" / "ready" / "failed", page_count=None, error=None)` | lecture |
| GET /api/lectures/{id} | `db.get(Lecture, id)` | lecture or `None` (fields: status, page_count, language, title) |
| POST .../summary | `get_summary(db, lecture_id, "en"/"ar")` -> if not `None` return `.content` (cache hit, no LLM call); else generate, then `save_summary(db, lecture_id, language, content_dict)` | summary |
| POST .../quiz | `create_quiz(db, lecture_id, questions)` (list of dicts, format below) | quiz with `.id` and `.questions` (each has `.id`) |
| POST /api/quizzes/{id}/submit | `submit_quiz(db, quiz_id, user_id, {question_id: answer})` | dict (below) |
| GET /api/quizzes/{id}/analysis | `get_analysis(db, quiz_id, user_id=None)` | dict, or `None` if the quiz was never submitted |
| history page (optional) | `list_history(db, user_id)` | list of dicts |

Important: `create_*` functions return ORM objects. Return plain dicts (e.g. `{"id": lecture.id}`) from your endpoints.
`submit_quiz` raises `ValueError` if the quiz does not exist -> answer 404.

## 6. Data formats
**Question dict** (what the quiz generator, Member 5, must produce):
```json
{"type": "MCQ", "text": "...", "options": ["...", "...", "...", "..."], "correct_answer": "B",
 "topic": "Activation Functions", "source_page": 8, "explanation": "...", "validated": true}
```
TF questions: no `options`, `correct_answer` is `"True"` or `"False"`.

**Answers sent by the student:** `{ "12": "B", "13": "true", "14": "A" }` (question id -> letter, or True/False; Arabic `صح`/`خطأ` also accepted). Missing questions count as wrong.

**`submit_quiz` result:**
```json
{"result_id": 5, "score": 6, "correct": 6, "wrong": 5, "total": 11, "percentage": 54.5,
 "wrong_questions": [{"question_id": 12, "text": "...", "your_answer": "B", "correct_answer": "A",
                      "topic": "...", "source_page": 8, "explanation": "..."}]}
```
**`get_analysis` result:** `score, total, percentage, topics[{topic, correct, total, percentage, level, review_pages}], strong_topics, revise_topics`.
Level rules: >= 90% Excellent, >= 70% Good, otherwise Needs Revision (only those list `review_pages`).

## 7. Minimal FastAPI wiring (illustration - adapt names to your project)
```python
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from db.database import get_db, init_db
from db import repository as repo

app = FastAPI()
init_db()

class SubmitBody(BaseModel):
    user_id: int
    answers: dict[int, str]          # {question_id: "B" or "True"}

@app.post("/api/quizzes/{quiz_id}/submit")
def submit(quiz_id: int, body: SubmitBody, db: Session = Depends(get_db)):
    try:
        return repo.submit_quiz(db, quiz_id, body.user_id, body.answers)
    except ValueError as e:
        raise HTTPException(404, str(e))

@app.get("/api/quizzes/{quiz_id}/analysis")
def analysis(quiz_id: int, db: Session = Depends(get_db)):
    result = repo.get_analysis(db, quiz_id)
    if result is None:
        raise HTTPException(404, "This quiz has not been submitted yet")
    return result
```

## 8. Notes
- Embeddings are NOT stored here; they stay in ChromaDB. Use the same `lecture_id` as metadata there.
- `lectures.status` flow: `uploaded -> processing -> ready` (or `failed` with an error message).
- Every quiz question stores `topic` and `source_page`; the analysis depends on them, so the generator must always fill them.
- Summaries are unique per (lecture, language); saving again overwrites.
