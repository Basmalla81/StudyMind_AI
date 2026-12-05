"""Topic-based performance analysis (v1: count correct/wrong per topic)."""
from __future__ import annotations

# Thresholds (percent). Matches the document's example:
# 5/5 -> Excellent, 4/5 -> Good, 2/5 -> Needs Revision.
EXCELLENT_MIN = 90.0
GOOD_MIN = 70.0


def classify(correct: int, total: int) -> str:
    pct = 100.0 * correct / total if total else 0.0
    if pct >= EXCELLENT_MIN:
        return "Excellent"
    if pct >= GOOD_MIN:
        return "Good"
    return "Needs Revision"


def build_analysis(score: int, total: int, topic_rows: list[tuple[str, int, int]],
                   wrong_pages: dict[str, list[int]]) -> dict:
    topics = []
    for topic, correct, t in topic_rows:
        level = classify(correct, t)
        topics.append({
            "topic": topic,
            "correct": correct,
            "total": t,
            "percentage": round(100.0 * correct / t, 1) if t else 0.0,
            "level": level,
            "review_pages": sorted(set(wrong_pages.get(topic, []))) if level == "Needs Revision" else [],
        })
    topics.sort(key=lambda x: x["percentage"])  # weakest first
    return {
        "score": score,
        "total": total,
        "percentage": round(100.0 * score / total, 1) if total else 0.0,
        "topics": topics,
        "strong_topics": [x["topic"] for x in topics if x["level"] in ("Excellent", "Good")],
        "revise_topics": [x["topic"] for x in topics if x["level"] == "Needs Revision"],
    }
