"""Real-world validation on actual lecture PDFs (REAL_WORLD_PDF_VALIDATION_REPORT.md)."""

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("ASSETS_DIR", str(ROOT / "lecture_assets" / "_validation"))
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from processing import process_lecture  # noqa: E402
from rag import vision_jobs  # noqa: E402
from rag.config import get_settings  # noqa: E402
from step_multimodal import count_by_type, take_pending_figures  # noqa: E402
from step_tables import _layout_model, tables_on_page  # noqa: E402

LLM_PAUSE = 6.0
CSV_HEADER = ["id", "lecture_id", "needs", "answerable", "question", "answer",
              "insufficient_context", "cited_pages", "cited_types", "gold_pages",
              "page_hit_top5", "auto_keys_ok", "auto_cites_gold", "error",
              "faithfulness_0_2", "correctness_0_2", "citation_ok_0_1", "clarity_0_2",
              "grader", "notes"]


def load_previous(json_path: Path, csv_path: Path) -> tuple[dict, dict]:
    """Lectures and CSV rows already saved today (a run stopped half-way)."""
    lectures, rows = {}, {}
    if json_path.is_file():
        lectures = json.loads(json_path.read_text(encoding="utf-8")).get("lectures", {})
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            if next(reader, None) == CSV_HEADER:
                rows = {row[0]: row for row in reader}
    return lectures, rows


def save(summary: dict, rows: dict, json_path: Path, csv_path: Path, write_csv: bool) -> None:
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if write_csv:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADER)
            writer.writerows(rows.values())


def has_keys(text: str, keys: list[str]) -> bool:
    text = " ".join(text.lower().split())
    return bool(keys) and all(" ".join(k.lower().split()) in text for k in keys)


def table_comparison(pdf: str) -> dict:
    out = {}
    with pymupdf.open(pdf) as document:
        raw = []
        with _layout_model(False):
            for number, page in enumerate(document, start=1):
                if page.find_tables(strategy="text").tables:
                    raw.append(number)
        out["text_raw_pages"] = raw
        for strategy in ("lines", "text", "auto"):
            found = [(n, t["strategy"], len(t["rows"]), len(t["header"]))
                     for n, page in enumerate(document, start=1) for t in tables_on_page(page, n, strategy)]
            out[strategy] = {"tables": len(found), "pages": sorted({f[0] for f in found}),
                             "shapes": [f"p{n}:{r}x{c}({s})" for n, s, r, c in found]}
    return out


def ask(pipeline, lecture_id, question):
    start = time.time()
    try:
        r = pipeline.answer(lecture_id, question)
        return r, time.time() - start, None
    except Exception as error:          # LLM errors are recorded, not hidden
        return None, time.time() - start, repr(error)[:200]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="folder that contains the lecture PDFs")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--only", help="comma-separated lecture ids")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)     # progress is visible even if the run is stopped

    settings = get_settings()
    data = json.loads((ROOT / "eval" / "real_world_questions.json").read_text(encoding="utf-8"))
    lectures = [l for l in data["lectures"] if not args.only or l["lecture_id"] in args.only.split(",")]

    from rag.embeddings import get_embedder
    from rag.llm_service import LLMService
    from rag.rag_pipeline import RAGPipeline
    from rag.retriever import Retriever
    from rag.vector_store import VectorStore

    embedder = get_embedder()
    summary = {"date": date.today().isoformat(), "settings": {
        "embedding_model": settings.embedding_model, "llm_model": settings.llm_model,
        "vision_model": settings.vision_model, "vision_mode": settings.vision_mode,
        "ocr_enabled": settings.ocr_enabled, "ocr_engine": settings.ocr_engine,
        "ocr_languages": settings.ocr_languages, "table_strategy": settings.table_strategy,
        "image_max_per_lecture": settings.image_max_per_lecture}, "lectures": {}}
    today = date.today().isoformat()
    json_path = ROOT / "eval" / f"real_world_validation_{today}.json"
    csv_path = ROOT / "eval" / f"real_world_results_{today}.csv"
    summary["lectures"], rows = load_previous(json_path, csv_path)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = VectorStore(folder, embedder, collection_name="validation")
        retriever = Retriever(store, embedder)
        pipeline = RAGPipeline(store, retriever, LLMService())

        for lecture in lectures:
            lid, pdf = lecture["lecture_id"], str(Path(args.folder) / lecture["file"])
            print(f"\n===== {lid}: {lecture['file']}")
            info = {"file": lecture["file"]}
            with pymupdf.open(pdf) as document:
                info["pages"] = len(document)

            t = time.time()
            info["tables_comparison"] = table_comparison(pdf)
            info["tables_comparison_seconds"] = round(time.time() - t, 1)
            print("tables:", {k: v if k == "text_raw_pages" else (v["tables"], v["pages"])
                              for k, v in info["tables_comparison"].items() if k != "text_raw_pages"},
                  "| raw text-strategy pages:", len(info["tables_comparison"]["text_raw_pages"]))

            # ---- the upload path (vision deferred) ----
            t0 = time.time()
            result = process_lecture(pdf, lid, defer_vision=True)
            info["processing_seconds"] = round(time.time() - t0, 1)
            pending = take_pending_figures(result["multimodal"])
            count = store.index_lecture(result["chunks"])
            info["chat_ready_seconds"] = round(time.time() - t0, 1)
            info["chunks_at_upload"] = count_by_type(result["chunks"])
            info["empty_pages_after_ocr"] = result["empty_pages"]
            mm = result["multimodal"]
            info["ocr"] = mm.get("ocr")
            images = dict(mm.get("images", {}))
            images.pop("figures", None)
            info["images"] = images
            print(f"processing {info['processing_seconds']} s, chat-ready {info['chat_ready_seconds']} s,"
                  f" chunks {info['chunks_at_upload']}, OCR {info['ocr'].get('status')} pages {info['ocr'].get('pages')}"
                  f" rejected {info['ocr'].get('failed_pages')}, figures pending {len(pending)}")

            # ---- background vision job + a question while it runs ----
            t1 = time.time()
            job = vision_jobs.schedule(lid, pending, settings=settings, store=store)
            first = next(q for q in data["questions"] if q["lecture_id"] == lid and q["answerable"])
            during = {"job_status_when_asked": vision_jobs.status(lid, settings)["status"],
                      "question": first["question"]}
            if not args.no_llm:
                r, secs, error = ask(pipeline, lid, first["question"])
                during.update(seconds=round(secs, 1), error=error,
                              answered=bool(r and not r.insufficient_context),
                              pages=[s.page_number for s in r.sources] if r else None)
            info["question_during_job"] = during
            print("asked during job:", during)
            while vision_jobs.status(lid, settings)["status"] in ("queued", "running"):
                time.sleep(2)
            job = vision_jobs.status(lid, settings)
            job["wall_seconds"] = round(time.time() - t1, 1)
            new = job.get("described") or 0
            job["seconds_per_new_description"] = round(job["wall_seconds"] / new, 1) if new else None
            kinds = {}
            for f in pending:
                a = f.get("analysis") or {}
                kinds[a.get("kind", a.get("status", "?"))] = kinds.get(a.get("kind", a.get("status", "?")), 0) + 1
            job["kinds"] = kinds
            info["vision_job"] = job
            print("vision job:", {k: job.get(k) for k in ("status", "total", "described", "cached", "failed",
                                                          "skipped", "chunks_indexed", "wall_seconds", "kinds")})

            # ---- questions ----
            qs = [q for q in data["questions"] if q["lecture_id"] == lid]
            info["questions"] = []
            for q in qs:
                hits = retriever.search_all(lid, q["question"], top_k=5)
                kept = retriever.retrieve(lid, q["question"])
                rec = {"id": q["id"], "page_hit_top5": any(h.page_number in q["gold_pages"] for h in hits),
                       "best_distance": round(hits[0].distance, 3) if hits else None,
                       "passed_gate": bool(kept), "top5_types": [h.content_type for h in hits]}
                answer = ""
                if not args.no_llm:
                    r, secs, error = ask(pipeline, lid, q["question"])
                    rec.update(seconds=round(secs, 1), error=error)
                    if r:
                        answer = r.answer
                        rec.update(insufficient=r.insufficient_context,
                                   cited_pages=[s.page_number for s in r.sources],
                                   cited_types=[s.content_type for s in r.sources],
                                   keys_ok=has_keys(r.answer, q["keys"]) and not r.insufficient_context,
                                   cites_gold=any(s.page_number in q["gold_pages"] for s in r.sources))
                    time.sleep(LLM_PAUSE)
                info["questions"].append(rec)
                rows[q["id"]] = [q["id"], lid, q["needs"], q["answerable"], q["question"], answer,
                             rec.get("insufficient"), rec.get("cited_pages"), rec.get("cited_types"),
                             q["gold_pages"], rec["page_hit_top5"], rec.get("keys_ok"), rec.get("cites_gold"),
                             rec.get("error") or "", "", "", "", "", ""]
                print(f"  {q['id']}: top5 page {'Y' if rec['page_hit_top5'] else 'n'} best {rec['best_distance']}"
                      f" gate {'Y' if rec['passed_gate'] else 'n'} | "
                      + ("ERROR " + rec["error"] if rec.get("error") else
                         ("declined" if rec.get("insufficient") else f"answered {rec.get('cited_pages')} keys {rec.get('keys_ok')}")
                         if not args.no_llm else ""))
            info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            summary["lectures"][lid] = info
            save(summary, rows, json_path, csv_path, write_csv=not args.no_llm)
            print(f"saved {lid} -> {json_path.name}")

        del pipeline, retriever, store

    if not args.no_llm:
        print(f"\nAnswers: {csv_path}")
    print(f"Summary: {json_path}")

if __name__ == "__main__":
    main()
