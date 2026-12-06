"""

Input : the "pages" list returned by processing.process_lecture()
Output: a list of MCQ and True/False questions, each one tied to a topic and
        to the lecture page that proves its answer.

How it works:
  1. Split the lecture into sections (same helper as the summarizer).
  2. Ask the LLM for questions on each section (JSON answer).
     Every question must come with "evidence": a sentence copied from the lecture.
  3. VALIDATE every question in plain Python (no LLM). We keep it only if
       - the structure is correct (4 distinct options / a clear True or False), and
       - the evidence sentence really exists in a lecture page.
     The page where the evidence is found becomes the question's source_page,
     so the citation is correct by construction.
  4. Pick questions evenly from all sections and shuffle the MCQ options.

Run from the project root:
    python -m summarization_quiz.quiz_generator path/to/lecture.pdf --lang en --n 8
"""

import math
import random
import re

from rag.llm_service import LLMError
from summarization_quiz.summarizer import (
    LANGUAGE_NAMES,
    SummaryLLM,
    ensure_has_text,
    group_pages,
    section_text,
)

# ============================================================
# Settings
# ============================================================

SECTION_WORDS = 1200
MIN_EVIDENCE_CHARS = 15          # shorter evidence is too easy to match by accident
TF_OPTIONS = ["True", "False"]   # the UI can translate these labels

SYSTEM_PROMPT = """You write exam questions for university students from ONE part of a lecture.

RULES
- Use ONLY the lecture text. Never use outside knowledge.
- Write the questions and options in {language}. Keep technical terms, formulas and code in their original form.
- Ask about important ideas, definitions and facts. Skip trivial details (slide numbers, the lecturer's name).
- Mix the types: about 2 MCQ for every 1 TF.
- MCQ: exactly 4 options, only one correct. The 3 wrong options must be plausible but clearly wrong according to the text.
- Do not write "NOT" or "EXCEPT" questions.
- TF: write a statement. About half of the TF statements must be true and half false. For a false one, take a true statement from the text and change one key fact.
- Every question must make sense on its own. Never use words like "thus", "above" or "this example" without saying what they refer to.
- Never write two questions about the same sentence of the text.
- Every question needs "evidence": ONE sentence (max 25 words) copied EXACTLY from the lecture text, in its original language. Never translate or paraphrase it.
- "source_page" is the page number (from the [Page N] markers) where the evidence is.
- "topic" is a short, specific topic name (2-4 words). Reuse a topic from the "Topics already used" list ONLY when the question is about exactly the same subject; otherwise write a new topic.

Return ONLY one JSON object:
{"questions": [
  {"type": "MCQ", "question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0,
   "topic": "...", "source_page": 3, "evidence": "..."},
  {"type": "TF", "question": "a statement", "answer": true,
   "topic": "...", "source_page": 3, "evidence": "..."}
]}"""


# ============================================================
# 1. Validation helpers (plain Python, no LLM)
# ============================================================

def _norm(text: str) -> str:
    """Lowercase and keep letters/digits only, so spacing, punctuation and
    Arabic diacritics do not break the evidence match."""
    return re.sub(r"[\W_]+", "", str(text).lower())


def find_evidence_page(evidence: str, claimed_page, pages: dict[int, str]):
    """Return the page number whose text contains the evidence, or None."""
    needle = _norm(evidence)
    if len(needle) < MIN_EVIDENCE_CHARS:
        return None
    order = [claimed_page] if claimed_page in pages else []
    order += [number for number in pages if number != claimed_page]
    for number in order:
        if needle in _norm(pages[number]):
            return number
    return None


def _to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def validate_question(raw, pages: dict[int, str], rng: random.Random):
    """Return a clean question dict, or None if the question is not acceptable."""
    if not isinstance(raw, dict):
        return None

    kind = str(raw.get("type", "")).strip().upper().replace("/", "").replace("_", "")
    kind = {"MCQ": "MCQ", "TF": "TF", "TRUEFALSE": "TF"}.get(kind)
    text = str(raw.get("question", "")).strip()
    topic = str(raw.get("topic", "")).strip()
    evidence = str(raw.get("evidence", "")).strip()
    if not (kind and text and topic and evidence):
        return None

    # The evidence must really be in the lecture -> this is the grounding check.
    page = find_evidence_page(evidence, raw.get("source_page"), pages)
    if page is None:
        return None

    if kind == "MCQ":
        options = raw.get("options")
        index = raw.get("answer_index")
        if not isinstance(options, list) or len(options) != 4:
            return None
        options = [str(option).strip() for option in options]
        if any(not option for option in options):
            return None
        if len({option.lower() for option in options}) != 4:      # duplicates
            return None
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= 3:
            return None
        correct = options[index]
        rng.shuffle(options)            # LLMs like to put the answer first
    else:
        answer = _to_bool(raw.get("answer"))
        if answer is None:
            return None
        options = list(TF_OPTIONS)
        correct = "True" if answer else "False"

    return {
        "type": kind,
        "text": text,
        "options": options,
        "correct_answer": correct,
        "topic": topic,
        "source_page": page,
        "evidence": evidence,
    }


# ============================================================
# 2. The main function
# ============================================================

def to_db_questions(questions: list[dict]) -> list[dict]:
    """Convert generate_quiz() items to db.repository.create_quiz() dicts."""
    letters = "ABCD"
    converted = []
    for q in questions:
        kind = q["type"]
        options = q.get("options")
        correct = str(q["correct_answer"])
        if kind == "MCQ":
            opts = list(options or [])
            try:
                idx = opts.index(correct)
            except ValueError:
                lowered = [o.strip().casefold() for o in opts]
                c_norm = correct.strip().casefold()
                idx = lowered.index(c_norm) if c_norm in lowered else -1
            if 0 <= idx < len(letters):
                correct = letters[idx]
            db_options = opts
        else:
            db_options = None

        converted.append({
            "type": kind,
            "text": q["text"],
            "options": db_options,
            "correct_answer": correct,
            "topic": q.get("topic") or "General",
            "source_page": q.get("source_page"),
            "explanation": q.get("explanation") or q.get("evidence"),
            "validated": bool(q.get("validated", bool(q.get("evidence")))),
        })
    return converted


def _normalize_types(types: list[str] | None) -> set[str]:
    if types is None:
        return {"MCQ", "TF"}
    allowed = set()
    for t in types:
        key = str(t).strip().upper().replace("/", "").replace("_", "")
        mapped = {"MCQ": "MCQ", "TF": "TF", "TRUEFALSE": "TF"}.get(key)
        if mapped:
            allowed.add(mapped)
    if not allowed:
        raise ValueError("types must contain 'MCQ' and/or 'TF'.")
    return allowed


def generate_quiz(pages: list[dict], language: str = "en", num_questions: int = 10,
                  llm=None, section_words: int = SECTION_WORDS, seed=None,
                  types: list[str] | None = None) -> dict:
    """
    pages         : process_lecture(...)["pages"]
    language      : "en" or "ar" (the language of the questions)
    num_questions : how many questions we want (at most)
    llm           : any object with generate_json(system_prompt, user_message) -> dict
    seed          : fixes the option shuffling (useful in tests)
    Raises ValueError for bad input or when no valid question was produced,
    LLMError if the LLM fails.
    """
    if language not in LANGUAGE_NAMES:
        raise ValueError('language must be "en" or "ar".')
    if not 1 <= num_questions <= 30:
        raise ValueError("num_questions must be between 1 and 30.")
    allowed_types = _normalize_types(types)

    groups = group_pages(pages, section_words)
    if not groups:
        raise ValueError("There is no text to build a quiz from.")
    ensure_has_text(groups)

    # A long lecture can have more sections than questions: use evenly spaced
    # sections so the quiz still covers the whole lecture with fewer LLM calls.
    if len(groups) > num_questions:
        step = len(groups) / num_questions
        groups = [groups[int(i * step)] for i in range(num_questions)]

    per_section = min(8, math.ceil(num_questions / len(groups)) + 2)   # +2: some will be rejected
    system_prompt = SYSTEM_PROMPT.replace("{language}", LANGUAGE_NAMES[language])
    llm = llm or SummaryLLM()
    rng = random.Random(seed)

    pools, topics_used, rejected = [], [], 0
    used_evidence = set()      # two questions on the same sentence would give each other away
    for group in groups:
        group_pages_text = {p["page_number"]: p["text"] for p in group}
        user_message = (
            f"Write exactly {per_section} questions.\n"
            f"Topics already used: {', '.join(topics_used) or 'none'}\n\n"
            f"LECTURE TEXT\n{section_text(group)}"
        )
        data = llm.generate_json(system_prompt, user_message)
        raw_questions = data.get("questions") if isinstance(data, dict) else None

        pool, seen = [], set()
        for raw in raw_questions if isinstance(raw_questions, list) else []:
            question = validate_question(raw, group_pages_text, rng)
            if question is None or question["type"] not in allowed_types:
                rejected += 1
                continue
            key = _norm(question["text"])
            evidence_key = _norm(question["evidence"])
            if key in seen or evidence_key in used_evidence:
                rejected += 1
                continue
            seen.add(key)
            used_evidence.add(evidence_key)
            pool.append(question)
            if question["topic"] not in topics_used:
                topics_used.append(question["topic"])
        pools.append(pool)

    # Take one question from each section in turn until we have enough.
    # Every 3rd question is True/False, so the quiz mixes both types
    # (the LLM tends to list its MCQ first).
    picked = []
    while len(picked) < num_questions and any(pools):
        for pool in pools:
            if pool and len(picked) < num_questions:
                if allowed_types == {"MCQ", "TF"}:
                    wanted = "TF" if (len(picked) + 1) % 3 == 0 else "MCQ"
                    chosen = next((item for item in pool if item["type"] == wanted), pool[0])
                else:
                    chosen = pool[0]
                pool.remove(chosen)
                picked.append(chosen)

    if not picked:
        raise ValueError("No valid questions could be generated from this lecture.")

    for number, question in enumerate(picked, start=1):
        question["id"] = f"q{number}"

    return {
        "language": language,
        "requested": num_questions,
        "generated": len(picked),
        "rejected": rejected,
        "questions": picked,
    }


# ============================================================
# 3. Try it from the command line
# ============================================================

def _print_quiz(quiz: dict) -> None:
    print(f"\n{quiz['generated']} questions (asked for {quiz['requested']}, "
          f"rejected {quiz['rejected']} bad ones)\n")
    for question in quiz["questions"]:
        print(f"{question['id']} [{question['type']}] ({question['topic']}, page {question['source_page']})")
        print(f"   {question['text']}")
        for option in question["options"]:
            mark = "*" if option == question["correct_answer"] else " "
            print(f"   {mark} {option}")
        print(f"   evidence: {question['evidence']}\n")


if __name__ == "__main__":
    import argparse

    from dotenv import load_dotenv

    from processing import LectureProcessingError, process_lecture

    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate a quiz from a lecture PDF.")
    parser.add_argument("pdf", help="path to the lecture PDF")
    parser.add_argument("--lang", default="en", choices=["en", "ar"], help="quiz language")
    parser.add_argument("--n", type=int, default=8, help="number of questions")
    args = parser.parse_args()

    try:
        lecture = process_lecture(args.pdf, "cli_test", include_extras=False)
        _print_quiz(generate_quiz(lecture["pages"], args.lang, args.n))
    except (LectureProcessingError, ValueError, LLMError) as error:
        print(f"Error: {error}")