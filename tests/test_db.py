from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.models import Base
from db import repository as repo


def make_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)()


def build_quiz(db):
    user = repo.get_or_create_user(db, "Sara", "sara@example.com")
    lec = repo.create_lecture(db, user.id, "Neural Networks", "en", "uploads/nn.pdf", 20)
    qs = []
    for topic, n, page in [("Neural Networks", 5, 3), ("Activation Functions", 5, 8), ("Backpropagation", 5, 12)]:
        for i in range(n):
            qs.append({"type": "MCQ", "text": f"{topic} q{i}", "options": ["a1", "b1", "c1", "d1"],
                       "correct_answer": "A", "topic": topic, "source_page": page})
    qs.append({"type": "TF", "text": "tf", "correct_answer": "True", "topic": "Backpropagation", "source_page": 13})
    return user, repo.create_quiz(db, lec.id, qs)


def test_submit_and_analysis_matches_document_example():
    db = make_db()
    user, quiz = build_quiz(db)
    ids = [q.id for q in quiz.questions]
    answers = {}
    for q in quiz.questions:
        topic_idx = [x for x in quiz.questions if x.topic == q.topic].index(q)
        right = {"Neural Networks": 4, "Activation Functions": 2, "Backpropagation": 6}[q.topic]
        correct = topic_idx < right
        answers[q.id] = (q.correct_answer if correct else "B") if q.type == "MCQ" else ("true" if correct else "false")
    res = repo.submit_quiz(db, quiz.id, user.id, answers)
    assert res["total"] == 16 and res["score"] == 12 and res["wrong"] == 4
    an = repo.get_analysis(db, quiz.id)
    levels = {t["topic"]: t["level"] for t in an["topics"]}
    assert levels == {"Neural Networks": "Good", "Activation Functions": "Needs Revision", "Backpropagation": "Excellent"}
    assert an["revise_topics"] == ["Activation Functions"]
    assert an["topics"][0]["review_pages"] == [8]          # weakest topic first, with pages to review
    assert len(repo.list_history(db, user.id)) == 1


def test_unanswered_and_option_text_and_arabic_tf():
    db = make_db()
    user, quiz = build_quiz(db)
    first = quiz.questions[0]
    assert repo.is_correct(first, "a1") and repo.is_correct(first, " a ")      # letter or option text
    tf = quiz.questions[-1]
    assert repo.is_correct(tf, "صح") and not repo.is_correct(tf, "خطأ")
    res = repo.submit_quiz(db, quiz.id, user.id, {})                              # nothing answered
    assert res["score"] == 0 and res["wrong"] == 16


def test_summary_cache_is_upserted():
    db = make_db()
    user, quiz = build_quiz(db)
    lid = quiz.lecture_id
    repo.save_summary(db, lid, "en", {"main_topics": ["x"]})
    repo.save_summary(db, lid, "en", {"main_topics": ["y"]})
    assert repo.get_summary(db, lid, "en").content == {"main_topics": ["y"]}
    assert repo.get_summary(db, lid, "ar") is None


def test_is_correct_handles_option_text_stored_with_letter_answer():
    from db.models import Question
    q = Question(
        quiz_id=1,
        position=0,
        type="MCQ",
        text="Pick first",
        options=["Stack", "Queue", "Heap", "Tree"],
        correct_answer="Stack",
        topic="DS",
    )
    assert repo.is_correct(q, "A")
    assert repo.is_correct(q, "stack")
    assert not repo.is_correct(q, "B")
