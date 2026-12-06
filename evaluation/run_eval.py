"""
Run the StudyMind AI evaluation against the running FastAPI backend.

    python -m evaluation.run_eval --base-url http://localhost:8000 \
        --testset evaluation/datasets/testset.json --k 5 [--retriever pkg.mod:fn] [--judge pkg.mod:fn] [--save-db]

--retriever  callable (question, lecture_id, k) -> [{"page": int, "text": str}, ...]
             gives TRUE Recall@k. Without it, cited pages from the chat response are used as a proxy.
--judge      callable (prompt:str) -> str   (any LLM wrapper) enabling LLM-judged faithfulness/correctness/quiz support.
Adjust the request payloads in `Client` to match the final API agreed with Member 2.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import time
from datetime import datetime
from pathlib import Path

import requests

from . import metrics as M

# Suggested targets - agree on the final numbers with the team.
TARGETS = {
    "hit_at_k": 0.85, "recall_at_k": 0.80, "citation_precision": 0.80, "faithfulness": 0.90,
    "support_ratio": 0.70, "token_f1": 0.40, "correctness": 0.80, "refusal_ok": 0.90,
    "false_refusal": ("<=", 0.10), "structure_valid": 0.95, "page_support_ok": 0.85,
    "quiz_judge_supported": 0.90, "key_point_coverage": 0.75,
}


class Client:
    def __init__(self, base_url: str, timeout: int = 180):
        self.base, self.timeout = base_url.rstrip("/"), timeout

    def _post(self, path: str, payload: dict) -> dict:
        r = requests.post(f"{self.base}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def chat(self, lid, question, language):
        return self._post(f"/api/lectures/{lid}/chat", {"question": question, "language": language})

    def summary(self, lid, language):
        return self._post(f"/api/lectures/{lid}/summary", {"language": language})

    def quiz(self, lid, n=10):
        return self._post(f"/api/lectures/{lid}/quiz", {"num_questions": n, "types": ["MCQ", "TF"]})


def load_callable(spec):
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def load_page_texts(pdf_path: str) -> dict[int, str]:
    try:
        try:
            import pymupdf as fitz  # PyMuPDF
        except ImportError:
            import fitz
    except ImportError:
        return {}
    with fitz.open(pdf_path) as doc:
        return {i + 1: p.get_text() for i, p in enumerate(doc)}


# ------------------------------------------------------------------ RAG
def eval_rag(items, client, retriever, judge, k):
    rows = []
    for it in items:
        lang = it.get("language", "en")
        rel = set(it.get("relevant_pages") or [])
        answerable = it.get("answerable", True)
        t0 = time.perf_counter()
        try:
            resp, err = client.chat(it["lecture_id"], it["question"], lang), None
        except Exception as e:  # keep going; failures are counted
            resp, err = {}, str(e)
        latency = time.perf_counter() - t0
        answer = resp.get("answer", "")
        sources = resp.get("sources") or []
        cited = [
            s.get("page") if s.get("page") is not None else s.get("page_number")
            for s in sources
            if s.get("page") is not None or s.get("page_number") is not None
        ]
        row = {"id": it.get("id"), "language": lang, "answerable": answerable, "question": it["question"],
               "answer": answer, "cited_pages": cited, "grounded": resp.get("grounded"),
               "latency": latency, "error": err}
        if retriever and answerable and rel:
            chunks = retriever(it["question"], it["lecture_id"], k)
            retrieved, context, row["retrieval_source"] = [c["page"] for c in chunks], [c["text"] for c in chunks], "retriever"
        else:
            snippets = [s.get("snippet") if s.get("snippet") is not None else s.get("content", "") for s in sources]
            retrieved, context, row["retrieval_source"] = cited, snippets, "cited_pages_proxy"
        if answerable:
            row["false_refusal"] = float(resp.get("grounded") is False or err is not None)
            if rel:
                row["hit_at_k"] = M.hit_at_k(retrieved, rel, k)
                row["recall_at_k"] = M.recall_at_k(retrieved, rel, k)
                row["mrr"] = M.reciprocal_rank(retrieved, rel)
                row.update(M.citation_scores(cited, rel))
            if it.get("gold_answer") and answer:
                row["token_f1"] = M.token_f1(answer, it["gold_answer"])
            if answer and context:
                row["support_ratio"] = M.support_ratio(answer, context)
                if judge:
                    row["faithfulness"] = M.judge_faithfulness(judge, answer, context)
            if judge and it.get("gold_answer") and answer:
                row["correctness"] = M.judge_correctness(judge, it["question"], it["gold_answer"], answer)
        else:  # question NOT in the lecture: the system must say "insufficient information"
            row["refusal_ok"] = float(resp.get("grounded") is False)
        rows.append(row)
    return rows


# ------------------------------------------------------------------ Quiz
def eval_quiz(items, client, judge, out_dir):
    rows = []
    for it in items:
        lang = it.get("language", "en")
        pages = load_page_texts(it["pdf"]) if it.get("pdf") else {}
        try:
            quiz = client.quiz(it["lecture_id"], it.get("num_questions", 10))
        except Exception as e:
            rows.append({"lecture_id": it["lecture_id"], "language": lang, "error": str(e)})
            continue
        for q in quiz.get("questions", []):
            issues = M.validate_question_structure(q)
            row = {"lecture_id": it["lecture_id"], "language": lang, "type": q.get("type"),
                   "text": q.get("text"), "options": q.get("options"), "correct_answer": q.get("correct_answer"),
                   "topic": q.get("topic"), "source_page": q.get("source_page"),
                   "structure_valid": float(not issues), "issues": "; ".join(issues)}
            page_text = pages.get(q.get("source_page"), "")
            if page_text:
                row["support_score"] = M.question_support_score(q, page_text)
                row["page_support_ok"] = float(row["support_score"] >= 0.5)
                if judge:
                    sup = M.judge_quiz_support(judge, page_text, q)
                    row["quiz_judge_supported"] = None if sup is None else float(sup)
            rows.append(row)
    path = Path(out_dir) / "quiz_human_review.csv"      # fill in by hand: see human_eval_rubric.md
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["lecture_id", "language", "type", "question", "options", "correct_answer", "source_page",
                    "auto_issues", "clarity_1_5", "answer_correct_Y/N", "supported_by_lecture_Y/N", "difficulty_E/M/H", "notes"])
        for r in rows:
            w.writerow([r.get("lecture_id"), r.get("language"), r.get("type"), r.get("text"),
                        json.dumps(r.get("options"), ensure_ascii=False), r.get("correct_answer"),
                        r.get("source_page"), r.get("issues"), "", "", "", "", ""])
    return rows


# ------------------------------------------------------------------ Summary
def eval_summary(items, client, out_dir):
    rows = []
    path = Path(out_dir) / "summary_human_review.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["lecture_id", "language", "summary", "coverage_1_5", "accuracy_1_5", "organization_1_5",
                    "language_quality_1_5", "notes"])
        for it in items:
            lang = it.get("language", "en")
            try:
                s = client.summary(it["lecture_id"], lang)
            except Exception as e:
                rows.append({"lecture_id": it["lecture_id"], "language": lang, "error": str(e)})
                continue
            content = s.get("content", s)
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            rows.append({"lecture_id": it["lecture_id"], "language": lang,
                         "key_point_coverage": M.key_point_coverage(text, it.get("key_points", [])),
                         "length_words": len(text.split())})
            w.writerow([it["lecture_id"], lang, text, "", "", "", "", ""])
    return rows


# ------------------------------------------------------------------ aggregation / report
def aggregate(rows, fields):
    out = {f: M.mean([r.get(f) for r in rows]) for f in fields}
    out["n"] = len(rows)
    return out


def by_language(rows, fields):
    res = {"overall": aggregate(rows, fields)}
    for lang in sorted({r.get("language") for r in rows if r.get("language")}):
        res[lang] = aggregate([r for r in rows if r.get("language") == lang], fields)
    return res


def status(metric, value):
    if value is None or metric not in TARGETS:
        return ""
    t = TARGETS[metric]
    ok = value <= t[1] if isinstance(t, tuple) else value >= t
    return "PASS" if ok else "FAIL"


def md_section(title, table):
    langs = list(table.keys())
    metrics = [m for m in table["overall"] if m != "n"]
    lines = [f"## {title}", "", "| Metric | " + " | ".join(f"{l} (n={table[l]['n']})" for l in langs) + " | Target | Status |",
             "|---|" + "---|" * (len(langs) + 2)]
    for m in metrics:
        t = TARGETS.get(m)
        tt = f"<= {t[1]}" if isinstance(t, tuple) else (t if t is not None else "")
        vals = " | ".join("-" if table[l][m] is None else str(table[l][m]) for l in langs)
        lines.append(f"| {m} | {vals} | {tt} | {status(m, table['overall'][m])} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--testset", default="evaluation/datasets/testset.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--retriever")
    ap.add_argument("--judge")
    ap.add_argument("--out", default="evaluation/results")
    ap.add_argument("--name", default=f"eval-{datetime.now():%Y%m%d-%H%M}")
    ap.add_argument("--save-db", action="store_true", help="store the run in PostgreSQL (DATABASE_URL)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ts = json.loads(Path(a.testset).read_text(encoding="utf-8"))
    client, retriever, judge = Client(a.base_url), load_callable(a.retriever), load_callable(a.judge)

    report, details = {}, {}
    rag = eval_rag(ts.get("rag", []), client, retriever, judge, a.k)
    details["rag"] = rag
    rag_fields = ["hit_at_k", "recall_at_k", "mrr", "citation_precision", "citation_recall", "token_f1",
                  "support_ratio", "faithfulness", "correctness", "refusal_ok", "false_refusal"]
    report["rag"] = by_language(rag, rag_fields)
    for lang, tab in report["rag"].items():
        sel = rag if lang == "overall" else [r for r in rag if r["language"] == lang]
        tab["latency_p50_s"] = M.percentile([r["latency"] for r in sel], 50)
        tab["latency_p95_s"] = M.percentile([r["latency"] for r in sel], 95)
        tab["errors"] = sum(1 for r in sel if r.get("error"))
    quiz = eval_quiz(ts.get("quiz", []), client, judge, out)
    details["quiz"] = quiz
    report["quiz"] = by_language([r for r in quiz if not r.get("error")],
                                 ["structure_valid", "page_support_ok", "quiz_judge_supported"])
    summ = eval_summary(ts.get("summary", []), client, out)
    details["summary"] = summ
    report["summary"] = by_language([r for r in summ if not r.get("error")], ["key_point_coverage", "length_words"])

    stamp = a.name
    (out / f"{stamp}.json").write_text(json.dumps({"report": report, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# StudyMind AI evaluation - {stamp}", f"Top-k = {a.k}; retrieval source for Recall: "
          f"{'retriever' if retriever else 'cited pages (proxy)'}; LLM judge: {'yes' if judge else 'no'}\n"]
    md += [md_section(t.upper(), report[t]) for t in ("rag", "quiz", "summary") if report[t]["overall"]["n"]]
    (out / f"{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    if a.save_db:
        from db.database import SessionLocal
        from db.models import EvaluationItem, EvaluationRun
        with SessionLocal() as db:
            run = EvaluationRun(name=stamp, config={"k": a.k, "retriever": a.retriever, "judge": a.judge, "base_url": a.base_url},
                                metrics=report)
            for cat in ("rag", "quiz", "summary"):
                for r in details[cat]:
                    run.items.append(EvaluationItem(category=cat, language=r.get("language"), ref=str(r.get("id") or r.get("lecture_id")),
                                                    payload=json.loads(json.dumps(r, default=str))))
            db.add(run)
            db.commit()


if __name__ == "__main__":
    main()
