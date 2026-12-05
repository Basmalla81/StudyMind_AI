"""
Generate an evaluation test set automatically from a lecture PDF (synthetic test set).

    python -m evaluation.generate_testset lecture.pdf --lecture-id 1 --language en
    python -m evaluation.generate_testset lecture_ar.pdf --lecture-id 2 --language ar --append

For each lecture it creates:
  * answerable questions with a reference answer and the exact source page(s)  -> Recall@5, correctness
  * multi-page questions (need two adjacent pages)
  * questions that are NOT in the lecture                                      -> hallucination test
  * key points for the summary check
  * a quiz entry for the quiz checks
Every item is marked "reviewed": false. Open the JSON and review a sample (~20%), deleting bad items.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

from . import metrics as M

LANG = {"en": "English", "ar": "Arabic (Modern Standard Arabic)", "mixed": "the same language as the page text"}
QTYPES = ["definition", "factual", "explanation", "comparison"]

QA_PROMPT = """You are building a test set for a lecture question-answering system.
Read the lecture TEXT below and write ONE exam-style question that can be answered ONLY from this text, plus its correct answer.
Rules:
- Write the question and the answer in {lang}.
- Question type: {qtype} (definition = "what is X"; factual = a specific fact, number or step; comparison = difference between two things; explanation = why/how; synthesis = needs information from BOTH pages).
- The question must make sense on its own (never say "in this page" or "according to the text").
- The answer is 1-3 sentences and uses only facts found in the text.
Reply with JSON only: {{"question": "...", "gold_answer": "..."}}

TEXT:
{text}"""

UNANSWERABLE_PROMPT = """Below is an excerpt of a lecture. Write {n} questions that a student might plausibly ask about
this subject, but whose answers are NOT in the lecture (e.g. related advanced topics the lecture never mentions).
Include at least one question that is completely off-topic. Write the questions in {lang}.
Reply with JSON only: {{"questions": ["...", "..."]}}

LECTURE EXCERPT:
{text}"""

KEYPOINTS_PROMPT = """Read the lecture text below and list the {n} most important key points a good summary must contain
(main topics, key definitions, core ideas). Each key point is one short sentence in {lang}, using words from the lecture.
Reply with JSON only: {{"key_points": ["...", "..."]}}

LECTURE TEXT:
{text}"""


def read_pages(pdf: str) -> dict[int, str]:
    try:
        try:
            import pymupdf as fitz  # PyMuPDF (better Arabic extraction)
        except ImportError:
            import fitz
        with fitz.open(pdf) as doc:
            return {i + 1: p.get_text() for i, p in enumerate(doc)}
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        return {i + 1: (p.extract_text() or "") for i, p in enumerate(PdfReader(pdf).pages)}
    except ImportError:
        raise SystemExit("Install a PDF reader first:  python -m pip install pypdf   (or pymupdf)")


def clean_page(t: str) -> str:
    """Remove slide noise (page-number markers, copyright footers) so short slides are measured fairly."""
    keep = [ln for ln in t.splitlines() if "‹#›" not in ln and not ln.strip().startswith("©")]
    return "\n".join(keep).strip()


def spread(items: list, n: int) -> list:
    """Pick n items evenly spread over the list."""
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def generate(pages: dict[int, str], ask: Callable[[str], str], lecture_id: int, language: str, pdf: str = "",
             n_answerable: int = 12, n_multi: int = 2, n_unanswerable: int = 4, n_keypoints: int = 8,
             quiz_n: int = 10, min_support: float = 0.5, sleep: float = 0.0, min_chars: int = 250,
             page_cap: int = 3500) -> tuple[dict, dict]:
    lang = LANG.get(language, LANG["en"])
    pages = {p: clean_page(t) for p, t in pages.items()}
    eligible = [p for p, t in sorted(pages.items()) if len(t.strip()) >= min_chars]
    pairs = [(p, p + 1) for p in eligible if p + 1 in eligible]
    stats = {"asked": 0, "kept": 0, "dropped_unsupported": 0, "dropped_bad_json": 0}
    rag, counter = [], 0

    def pause():
        if sleep:
            time.sleep(sleep)

    def add_qa(page_ids: tuple, qtype: str):
        nonlocal counter
        text = "\n\n".join(f"[Page {p}]\n{pages[p][:page_cap]}" for p in page_ids)
        stats["asked"] += 1
        print(f"  question {stats['asked']}: pages {list(page_ids)} ... ", end="", flush=True)
        d = M.parse_json(ask(QA_PROMPT.format(lang=lang, qtype=qtype, text=text)))
        pause()
        q, a = str(d.get("question", "")).strip(), str(d.get("gold_answer", "")).strip()
        if not q or not a:
            stats["dropped_bad_json"] += 1
            print("dropped (bad output)", flush=True)
            return
        if M.support_ratio(a, [pages[p] for p in page_ids]) < min_support:   # answer must really come from the page
            stats["dropped_unsupported"] += 1
            print("dropped (answer not in page)", flush=True)
            return
        counter += 1
        stats["kept"] += 1
        print("kept", flush=True)
        rag.append({"id": f"{language}-{lecture_id}-{counter:02d}", "lecture_id": lecture_id, "language": language,
                    "question": q, "gold_answer": a, "relevant_pages": list(page_ids), "answerable": True,
                    "type": qtype if len(page_ids) == 1 else "multi_page", "reviewed": False})

    for i, p in enumerate(spread(eligible, n_answerable)):
        add_qa((p,), QTYPES[i % len(QTYPES)])
    for pr in spread(pairs, n_multi):
        add_qa(pr, "synthesis")

    full = "\n\n".join(pages[p][:page_cap] for p in eligible)
    if n_unanswerable > 0 and eligible:
        print("  writing out-of-scope questions ...", flush=True)
        d = M.parse_json(ask(UNANSWERABLE_PROMPT.format(n=n_unanswerable, lang=lang, text=full[:6000])))
        pause()
        for q in [str(x).strip() for x in d.get("questions", []) if str(x).strip()][:n_unanswerable]:
            counter += 1
            rag.append({"id": f"{language}-{lecture_id}-{counter:02d}", "lecture_id": lecture_id, "language": language,
                        "question": q, "gold_answer": "", "relevant_pages": [], "answerable": False,
                        "type": "out_of_scope", "reviewed": False,
                        "note": "CHECK: make sure the lecture really does not answer this"})

    key_points = []
    if n_keypoints > 0 and eligible:
        print("  extracting key points ...", flush=True)
        sampled = "\n\n".join(pages[p][:1500] for p in spread(eligible, 12))
        d = M.parse_json(ask(KEYPOINTS_PROMPT.format(n=n_keypoints, lang=lang, text=sampled)))
        key_points = [str(x).strip() for x in d.get("key_points", []) if str(x).strip()]

    out = {"rag": rag,
           "quiz": [{"lecture_id": lecture_id, "language": language, "pdf": pdf, "num_questions": quiz_n}],
           "summary": [{"lecture_id": lecture_id, "language": language, "key_points": key_points, "reviewed": False}]}
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--lecture-id", type=int, required=True, help="the lecture id used by the backend/database")
    ap.add_argument("--language", choices=["en", "ar", "mixed"], default="en")
    ap.add_argument("--out", default="evaluation/datasets/testset.json")
    ap.add_argument("--append", action="store_true", help="add to an existing testset.json (use for several lectures)")
    ap.add_argument("--n", type=int, default=12, help="answerable single-page questions")
    ap.add_argument("--multi", type=int, default=2, help="multi-page questions")
    ap.add_argument("--unanswerable", type=int, default=4)
    ap.add_argument("--keypoints", type=int, default=8)
    ap.add_argument("--quiz-n", type=int, default=10)
    ap.add_argument("--min-chars", type=int, default=250, help="ignore pages with less text (slides: try 150)")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between calls (free-tier rate limits)")
    a = ap.parse_args()

    from .llm import ask_llm
    pages = read_pages(a.pdf)
    print(f"Read {len(pages)} pages. Generating (this takes a few minutes) ...", flush=True)
    if not any(len(t.strip()) > 100 for t in pages.values()):
        raise SystemExit("No extractable text found in this PDF (scanned lecture? OCR is out of scope for v1).")
    new, stats = generate(pages, ask_llm, a.lecture_id, a.language, a.pdf, a.n, a.multi, a.unanswerable,
                          a.keypoints, a.quiz_n, sleep=a.sleep, min_chars=a.min_chars)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {"rag": [], "quiz": [], "summary": []}
    if a.append and out_path.exists():
        data.update(json.loads(out_path.read_text(encoding="utf-8")))
    for k in ("rag", "quiz", "summary"):
        data[k] = [x for x in data.get(k, []) if x.get("lecture_id") != a.lecture_id] + new[k]   # re-running replaces
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print(f"Questions kept: {stats['kept']}/{stats['asked']} (dropped: {stats['dropped_unsupported']} not supported by the page, "
          f"{stats['dropped_bad_json']} bad output); out-of-scope: {sum(1 for x in new['rag'] if not x['answerable'])}; "
          f"key points: {len(new['summary'][0]['key_points'])}")
    print("NEXT: open the file, review ~20% of the items, delete bad ones.")


if __name__ == "__main__":
    main()
