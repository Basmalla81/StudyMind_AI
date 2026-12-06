"""
Pure Python: no LLM, no API key, no internet.

Flow in the app:
  1. quiz = generate_quiz(pages, ...)              (quiz_generator.py)
  2. send public_questions(quiz["questions"]) to the frontend  <- no answers inside!
  3. the student answers -> the frontend sends {question_id: chosen_option_text}
  4. result = grade_quiz(quiz["questions"], answers)           <- this file

grade_quiz returns the score, the correct answer for every wrong question, and
the performance per topic (Excellent / Good / Needs Revision), as in section 2.4
of the project documentation.

Try it without any setup:
    python -m summarization_quiz.grader
"""

# ============================================================
# Settings: the levels of the performance table in the documentation
# (5/5 = Excellent, 4/5 = Good, 2/5 = Needs Revision)
# ============================================================

EXCELLENT_FROM = 0.9    # 90% or more
GOOD_FROM = 0.7         # 70% or more, otherwise "Needs Revision" (matches db/analysis.py)


def level_for(ratio: float) -> str:
    if ratio >= EXCELLENT_FROM:
        return "Excellent"
    if ratio >= GOOD_FROM:
        return "Good"
    return "Needs Revision"


# ============================================================
# Helpers
# ============================================================

def _same(a, b) -> bool:
    """Compare two answers ignoring spaces and upper/lower case."""
    if a is None or b is None:
        return False
    return str(a).strip().casefold() == str(b).strip().casefold()


def public_questions(questions: list[dict]) -> list[dict]:
    """The version of the quiz that is safe to send to the student's browser:
    no correct answer and no evidence (the evidence gives the answer away)."""
    hidden = {"correct_answer", "evidence"}
    return [{key: value for key, value in q.items() if key not in hidden} for q in questions]


# ============================================================
# The main function
# ============================================================

def grade_quiz(questions: list[dict], answers: dict) -> dict:
    """
    questions: quiz["questions"] from generate_quiz() (each has id, type, text,
               options, correct_answer, topic, source_page, evidence)
    answers  : {"q1": "chosen option text", "q2": "True", ...}
               A missing question (or None) counts as wrong and as unanswered.
    Raises ValueError if the quiz is empty or answers has an id that is not in the quiz.
    """
    if not questions:
        raise ValueError("The quiz has no questions.")

    known_ids = {q["id"] for q in questions}
    unknown = [qid for qid in answers if qid not in known_ids]
    if unknown:
        raise ValueError(f"Unknown question id: {unknown[0]}")

    results, topics = [], {}
    for q in questions:
        given = answers.get(q["id"])
        is_correct = _same(given, q["correct_answer"])
        results.append({
            "id": q["id"],
            "type": q["type"],
            "text": q["text"],
            "topic": q["topic"],
            "source_page": q["source_page"],
            "your_answer": given,
            "correct_answer": q["correct_answer"],
            "is_correct": is_correct,
            "evidence": q.get("evidence", ""),
        })

        # One entry per topic. "Neural Networks" and "neural networks " are the same topic.
        entry = topics.setdefault(q["topic"].strip().casefold(), {
            "topic": q["topic"].strip(), "correct": 0, "total": 0, "wrong_pages": set(),
        })
        entry["total"] += 1
        if is_correct:
            entry["correct"] += 1
        else:
            entry["wrong_pages"].add(q["source_page"])

    correct = sum(r["is_correct"] for r in results)
    total = len(results)

    topic_list = []
    for entry in topics.values():
        ratio = entry["correct"] / entry["total"]
        topic_list.append({
            "topic": entry["topic"],
            "correct": entry["correct"],
            "total": entry["total"],
            "percentage": round(ratio * 100, 1),
            "level": level_for(ratio),
            # where to go back in the lecture (pages of the questions answered wrong)
            "review_pages": sorted(entry["wrong_pages"]),
        })
    topic_list.sort(key=lambda t: t["percentage"])       # weakest topics first

    return {
        "score": correct,
        "total": total,
        "percentage": round(correct / total * 100, 1),
        "correct": correct,
        "wrong": total - correct,
        "unanswered": sum(r["your_answer"] is None for r in results),
        "results": results,
        "corrections": [r for r in results if not r["is_correct"]],
        "topics": topic_list,
    }


# ============================================================
# Demo (no LLM needed)
# ============================================================

def _print_result(result: dict) -> None:
    print(f"\nScore: {result['score']}/{result['total']} ({result['percentage']}%)  "
          f"correct: {result['correct']}  wrong: {result['wrong']}  "
          f"unanswered: {result['unanswered']}")

    print("\nCORRECTIONS")
    for item in result["corrections"]:
        print(f"  {item['id']} ({item['topic']}, page {item['source_page']}): {item['text']}")
        print(f"      your answer   : {item['your_answer']}")
        print(f"      correct answer: {item['correct_answer']}")

    print("\nTOPICS (weakest first)")
    for t in result["topics"]:
        pages = f"  -> review pages {t['review_pages']}" if t["review_pages"] else ""
        print(f"  {t['topic']:<24} {t['correct']}/{t['total']}  {t['level']}{pages}")


if __name__ == "__main__":
    demo_quiz = [
        {"id": "q1", "type": "MCQ", "text": "What does an epoch represent?",
         "options": ["One input pattern", "The whole training set", "One weight update", "One layer"],
         "correct_answer": "The whole training set", "topic": "Learning algorithm",
         "source_page": 21, "evidence": "Epoch : Presentation of the entire training set."},
        {"id": "q2", "type": "TF", "text": "The learning rate in the examples is 0.1.",
         "options": ["True", "False"], "correct_answer": "True", "topic": "Learning algorithm",
         "source_page": 33, "evidence": "..."},
        {"id": "q3", "type": "MCQ", "text": "Which layer has no activation function?",
         "options": ["Input layer", "Hidden layer", "Output layer", "Bias layer"],
         "correct_answer": "Input layer", "topic": "Layer types",
         "source_page": 29, "evidence": "..."},
        {"id": "q4", "type": "TF", "text": "A perceptron can represent XOR.",
         "options": ["True", "False"], "correct_answer": "False", "topic": "Perceptron limits",
         "source_page": 24, "evidence": "..."},
    ]
    demo_answers = {"q1": "The whole training set", "q2": "False", "q3": "Output layer"}  # q4 left empty
    _print_result(grade_quiz(demo_quiz, demo_answers))