"""
One-command health check for the StudyMind database part.

    python check_setup.py

It connects to the database in DATABASE_URL (or .env), makes sure the tables exist, runs a full
test flow (user -> lecture -> summary -> quiz -> submit -> analysis), prints PASS/FAIL for every
step, and deletes its own test data at the end. Copy the printed output and send it to whoever helps you.
(The password in DATABASE_URL is never printed.)
"""
import os
import sys
import traceback
import uuid
from pathlib import Path

env = Path(".env")
if env.exists():
    for line in env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

failed = []


def step(name, fn):
    try:
        out = fn()
        print(f"PASS  {name}" + (f"  -> {out}" if out else ""))
        return out
    except Exception as e:
        failed.append(name)
        print(f"FAIL  {name}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        if os.getenv("VERBOSE"):
            traceback.print_exc()


def main():
    from sqlalchemy import inspect, text
    from db.database import SessionLocal, engine, init_db
    from db import repository as repo
    from db.models import User

    step("connect to database", lambda: engine.connect().execute(text("SELECT 1")) and engine.url.render_as_string(hide_password=True))
    step("create tables if missing", init_db)
    expected = {"users", "lectures", "summaries", "quizzes", "questions", "results",
                "topic_performance", "evaluation_runs", "evaluation_items"}

    def tables():
        missing = expected - set(inspect(engine).get_table_names())
        assert not missing, f"missing tables: {sorted(missing)}"
        return "all 9 tables exist"
    step("tables exist", tables)

    db = SessionLocal()
    ctx = {}
    email = f"check-{uuid.uuid4().hex[:8]}@example.com"

    def s_user():
        ctx["user"] = repo.get_or_create_user(db, "Check User", email); return ctx["user"].id
    step("create user", s_user)

    def s_lecture():
        ctx["lec"] = repo.create_lecture(db, ctx["user"].id, "Test lecture", "en", "uploads/test.pdf", 10)
        repo.set_lecture_status(db, ctx["lec"].id, "ready", page_count=10); return ctx["lec"].id
    step("create lecture + status", s_lecture)

    def s_summary():
        repo.save_summary(db, ctx["lec"].id, "en", {"main_topics": ["a"]})
        repo.save_summary(db, ctx["lec"].id, "en", {"main_topics": ["b"]})
        assert repo.get_summary(db, ctx["lec"].id, "en").content == {"main_topics": ["b"]}
        return "saved + cached (upsert works)"
    step("summary save/cache", s_summary)

    def s_quiz():
        qs = [{"type": "MCQ", "text": f"q{i}", "options": ["a", "b", "c", "d"], "correct_answer": "A",
               "topic": "Topic A" if i < 5 else "Topic B", "source_page": 3 + i} for i in range(10)]
        qs.append({"type": "TF", "text": "tf", "correct_answer": "True", "topic": "Topic B", "source_page": 9})
        ctx["quiz"] = repo.create_quiz(db, ctx["lec"].id, qs); return f"{len(ctx['quiz'].questions)} questions"
    step("create quiz", s_quiz)

    def s_submit():
        ans = {q.id: ("A" if q.topic == "Topic A" else "B") for q in ctx["quiz"].questions if q.type == "MCQ"}
        ans[ctx["quiz"].questions[-1].id] = "true"
        r = repo.submit_quiz(db, ctx["quiz"].id, ctx["user"].id, ans)
        assert r["total"] == 11 and r["score"] == 6, r
        return f"score {r['score']}/{r['total']}"
    step("submit + grade quiz", s_submit)

    def s_analysis():
        an = repo.get_analysis(db, ctx["quiz"].id)
        lv = {t["topic"]: t["level"] for t in an["topics"]}
        assert lv == {"Topic A": "Excellent", "Topic B": "Needs Revision"}, lv
        return lv
    step("performance analysis", s_analysis)

    step("history", lambda: len(repo.list_history(db, ctx["user"].id)) == 1 or (_ for _ in ()).throw(AssertionError("history")))

    def cleanup():
        db.delete(db.get(User, ctx["user"].id)); db.commit(); return "test data removed"
    step("cleanup", cleanup)
    db.close()

    print("\n" + ("ALL CHECKS PASSED - the database part works." if not failed
                  else f"{len(failed)} CHECK(S) FAILED: {failed}\nRun again with VERBOSE=1 for the full error."))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    try:
        main()
    except ImportError as e:
        print(f"FAIL  imports: {e}\nRun: pip install -r requirements.txt")
        sys.exit(1)
