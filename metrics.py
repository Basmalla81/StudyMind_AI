"""Evaluation metrics for StudyMind AI (Arabic + English aware, no heavy dependencies)."""
from __future__ import annotations

import json
import math
import re
import statistics
import unicodedata
from typing import Callable, Optional, Sequence

_AR_DIAC = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")        # tashkeel + tatweel
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_STOP = set("""a an the is are was were be been of in on at to for from by with and or as that this these those it its
into than then so such can may which what who whom how not no if but about between also
في من على الى إلى عن مع هو هي هذا هذه ذلك تلك التي الذي الذين كان كانت يكون ان أن إن او أو ثم قد لا ما كل بين
هناك عند حيث كما أي اي""".split())


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower().translate(_DIGITS)
    s = _AR_DIAC.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _stem(t: str) -> str:
    for p in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if t.startswith(p) and len(t) - len(p) >= 3:
            return t[len(p):]
    return t


def tokens(s: str, drop_stop: bool = True) -> list[str]:
    toks = [_stem(t) for t in normalize_text(s).split()]
    return [t for t in toks if not (drop_stop and (t in _STOP or len(t) < 2))]


# ------------------------------------------------------------------ retrieval
def hit_at_k(retrieved_pages: Sequence[int], relevant_pages: set[int], k: int = 5) -> float:
    """1.0 if ANY relevant page appears in the top-k results."""
    return 1.0 if set(retrieved_pages[:k]) & set(relevant_pages) else 0.0


def recall_at_k(retrieved_pages: Sequence[int], relevant_pages: set[int], k: int = 5) -> float:
    """Fraction of the relevant pages found in the top-k results."""
    if not relevant_pages:
        return 0.0
    return len(set(retrieved_pages[:k]) & set(relevant_pages)) / len(relevant_pages)


def reciprocal_rank(retrieved_pages: Sequence[int], relevant_pages: set[int]) -> float:
    for i, p in enumerate(retrieved_pages, 1):
        if p in relevant_pages:
            return 1.0 / i
    return 0.0


def citation_scores(cited_pages: Sequence[int], relevant_pages: set[int]) -> dict:
    cited, rel = set(cited_pages), set(relevant_pages)
    precision = len(cited & rel) / len(cited) if cited else 0.0
    recall = len(cited & rel) / len(rel) if rel else 0.0
    return {"citation_precision": precision, "citation_recall": recall}


# ------------------------------------------------------------------ answer quality
def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p or not g:
        return 0.0
    common = {}
    for t in p:
        if t in g:
            common[t] = min(p.count(t), g.count(t))
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def support_ratio(answer: str, context_chunks: Sequence[str]) -> float:
    """Cheap faithfulness proxy: share of the answer's content words found in the retrieved context."""
    a = set(tokens(answer))
    if not a:
        return 0.0
    ctx = set(tokens(" ".join(context_chunks)))
    return len(a & ctx) / len(a)


def key_point_coverage(summary_text: str, key_points: Sequence[str], threshold: float = 0.6) -> float:
    """Share of expected key points whose content words are mostly present in the summary."""
    if not key_points:
        return 0.0
    s = set(tokens(summary_text))
    hit = 0
    for kp in key_points:
        kt = set(tokens(kp))
        if kt and len(kt & s) / len(kt) >= threshold:
            hit += 1
    return hit / len(key_points)


# ------------------------------------------------------------------ LLM-as-judge (optional)
FAITHFULNESS_PROMPT = """You are a strict grader. Given a CONTEXT (lecture passages) and an ANSWER,
decide what fraction of the claims in the ANSWER are directly supported by the CONTEXT.
Reply with JSON only: {{"score": <0.0-1.0>, "unsupported_claims": [<strings>]}}

CONTEXT:
{context}

ANSWER:
{answer}"""

CORRECTNESS_PROMPT = """You are a strict grader. Compare the ANSWER with the REFERENCE for the QUESTION.
Score 1.0 if fully correct, 0.5 if partially correct, 0.0 if wrong or missing key facts.
Reply with JSON only: {{"score": <0.0|0.5|1.0>, "reason": "<short>"}}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""

QUIZ_SUPPORT_PROMPT = """Given a LECTURE PASSAGE and a quiz QUESTION with its claimed CORRECT ANSWER,
is the claimed answer supported by the passage (and the other options clearly wrong)?
Reply with JSON only: {{"supported": true|false, "reason": "<short>"}}

PASSAGE:
{passage}

QUESTION: {question}
OPTIONS: {options}
CLAIMED CORRECT ANSWER: {answer}"""


def parse_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def judge_faithfulness(llm: Callable[[str], str], answer: str, context_chunks: Sequence[str]) -> Optional[float]:
    d = parse_json(llm(FAITHFULNESS_PROMPT.format(context="\n---\n".join(context_chunks), answer=answer)))
    return float(d["score"]) if "score" in d else None


def judge_correctness(llm: Callable[[str], str], question: str, reference: str, answer: str) -> Optional[float]:
    d = parse_json(llm(CORRECTNESS_PROMPT.format(question=question, reference=reference, answer=answer)))
    return float(d["score"]) if "score" in d else None


def judge_quiz_support(llm: Callable[[str], str], passage: str, q: dict) -> Optional[bool]:
    d = parse_json(llm(QUIZ_SUPPORT_PROMPT.format(
        passage=passage, question=q.get("text"), options=q.get("options"), answer=q.get("correct_answer"))))
    return bool(d["supported"]) if "supported" in d else None


# ------------------------------------------------------------------ quiz checks
_TF_OK = {"true", "false", "t", "f", "صح", "خطأ", "صحيح", "غلط"}


def validate_question_structure(q: dict) -> list[str]:
    """Rule-based checks. Returns a list of issues (empty list = structurally valid)."""
    issues, t = [], q.get("type")
    opts = q.get("options") or []
    ca = str(q.get("correct_answer", "")).strip()
    if t not in ("MCQ", "TF"):
        issues.append("invalid type")
    if not str(q.get("text", "")).strip():
        issues.append("empty question text")
    if not q.get("topic"):
        issues.append("missing topic")
    if q.get("source_page") in (None, ""):
        issues.append("missing source_page")
    if t == "MCQ":
        if len(opts) != 4:
            issues.append(f"expected 4 options, got {len(opts)}")
        if len({normalize_text(str(o)) for o in opts}) != len(opts):
            issues.append("duplicate options")
        valid_letters = "ABCD"[:len(opts)]
        in_opts = normalize_text(ca) in {normalize_text(str(o)) for o in opts}
        if ca.upper() not in valid_letters and not in_opts:
            issues.append("correct_answer not among options")
    elif t == "TF" and ca.lower() not in _TF_OK:
        issues.append("TF answer must be True/False")
    return issues


def question_support_score(q: dict, page_text: str) -> float:
    """Lexical check that the question (and correct option) is grounded in the source page."""
    stem = q.get("text", "")
    if q.get("type") == "MCQ":
        opts, ca = q.get("options") or [], str(q.get("correct_answer", "")).strip()
        if len(ca) == 1 and ca.upper() in "ABCD" and ord(ca.upper()) - 65 < len(opts):
            stem += " " + str(opts[ord(ca.upper()) - 65])
        else:
            stem += " " + ca
    return support_ratio(stem, [page_text])


# ------------------------------------------------------------------ stats helpers
def mean(vals: Sequence[float]) -> Optional[float]:
    vals = [float(v) for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def percentile(vals: Sequence[float], p: float) -> Optional[float]:
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, math.ceil(p / 100 * len(vals)) - 1)], 3)
