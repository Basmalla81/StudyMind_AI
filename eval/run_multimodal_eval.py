"""Text-only pipeline vs."""

import argparse
import csv
import dataclasses
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from _common import ROOT, load_json  # noqa: E402

from make_multimodal_fixture import DEFAULT_PATH, build_fixture  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.retriever import Retriever  # noqa: E402
from step1_extract import extract_pages  # noqa: E402
from step2_clean import build_clean_pages  # noqa: E402
from step3_language import add_language  # noqa: E402
from step_chunk import build_chunks  # noqa: E402
from step_multimodal import apply_ocr_fallback, build_extra_chunks, count_by_type  # noqa: E402

K = 5
LLM_PAUSE = 6.0      # seconds between LLM calls (Groq free tier: 8000 tokens / minute)


def has_keys(text: str, keys: list[str]) -> bool:
    text = text.lower()
    return bool(keys) and all(k.lower() in text for k in keys)


def build_pipelines(pdf: str, lecture_id: str, settings) -> dict[str, list[dict]]:
    text_pages = add_language(build_clean_pages(extract_pages(pdf)))
    text_only = build_chunks(text_pages, lecture_id)

    pages = build_clean_pages(extract_pages(pdf))
    ocr = apply_ocr_fallback(pdf, pages, settings)
    enhanced = build_chunks(add_language(pages), lecture_id)
    extra, report = build_extra_chunks(pdf, lecture_id, settings)
    enhanced += extra

    print(f"OCR: {ocr.get('status')} {ocr.get('reason', '')}")
    print(f"Tables: {report['tables']}")
    images = report["images"]
    print(f"Figures saved: {images.get('saved')} | vision: {images.get('vision')}")
    print(f"Chunks  text-only: {count_by_type(text_only)}  |  enhanced: {count_by_type(enhanced)}\n")
    return {"text_only": text_only, "enhanced": enhanced}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM")
    parser.add_argument("--vision-key-from-llm", action="store_true",
                        help="enable vision with LLM_API_KEY (same provider, e.g. Groq)")
    args = parser.parse_args()

    settings = get_settings()
    data = load_json("eval/multimodal_eval_set.json")
    lecture_id = data["lecture_id"]
    pdf = str(DEFAULT_PATH if DEFAULT_PATH.exists() else build_fixture())

    from rag.embeddings import get_embedder
    from rag.vector_store import VectorStore

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = dataclasses.replace(settings, assets_dir=f"{folder}/assets")
        if args.vision_key_from_llm:
            settings = dataclasses.replace(settings, vision_enabled=True, vision_api_key=settings.llm_api_key)
        pipelines = build_pipelines(pdf, lecture_id, settings)

        embedder = get_embedder()
        print(f"Model: {embedder.model_name} | gate {settings.max_distance} | margin {settings.relative_margin}\n")
        stores, retrievers = {}, {}
        for name, chunks in pipelines.items():
            stores[name] = VectorStore(f"{folder}/{name}", embedder, collection_name="scratch")
            stores[name].index_lecture(chunks)
            retrievers[name] = Retriever(stores[name], embedder)

        rows = {}
        summary = {name: {"recall": 0, "evidence": 0, "context": 0, "rejected": 0} for name in pipelines}
        answerable = [q for q in data["questions"] if q["answerable"]]
        unanswerable = [q for q in data["questions"] if not q["answerable"]]
        # tb04 (empty table cell) is on-topic: retrieval SHOULD find the table;
        # only the LLM can say "not given". Gate rejection is measured on the rest.
        off_topic = [q for q in unanswerable if q["needs"] == "none"]

        print(f"{'id':6} {'needs':24} " + "  ".join(f"{n:>26}" for n in pipelines))
        for q in data["questions"]:
            cells = []
            for name in pipelines:
                hits = retrievers[name].search_all(lecture_id, q["question"], top_k=K)
                kept = retrievers[name].retrieve(lecture_id, q["question"], top_k=K)
                page_hit = any(h.page_number in q["gold_pages"] for h in hits)
                evidence = has_keys(" ".join(h.text for h in hits), q["keys"])
                context = has_keys(" ".join(h.text for h in kept), q["keys"])
                rows[(q["id"], name)] = {"kept": kept, "best": hits[0].distance if hits else None,
                                         "kinds": [h.content_type for h in kept]}
                s = summary[name]
                if q["answerable"]:
                    s["recall"] += page_hit
                    s["evidence"] += evidence
                    s["context"] += context
                    cells.append(f"page {'Y' if page_hit else 'n'} ev {'Y' if evidence else 'n'} "
                                 f"ctx {'Y' if context else 'n'} {hits[0].distance:.3f}")
                else:
                    s["rejected"] += q["needs"] == "none" and not kept
                    cells.append(f"{'rejected' if not kept else f'kept {len(kept)}':>17} {hits[0].distance:.3f}")
            print(f"{q['id']:6} {q['needs']:24} " + "  ".join(f"{c:>26}" for c in cells))

        print()
        for name, s in summary.items():
            print(f"{name:10} Recall@{K} (page) {s['recall']}/{len(answerable)} | Evidence@{K} "
                  f"{s['evidence']}/{len(answerable)} | context evidence {s['context']}/{len(answerable)} "
                  f"| gate rejection {s['rejected']}/{len(off_topic)}")

        if args.retrieval_only:
            return

        from rag.llm_service import LLMError, LLMService
        from rag.rag_pipeline import RAGPipeline

        llm = LLMService()
        out_path = ROOT / "eval" / f"multimodal_results_{date.today().isoformat()}.csv"
        answers = {name: {"keys": 0, "cites": 0, "declined": 0, "errors": 0} for name in pipelines}
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "pipeline", "needs", "answerable", "question", "answer",
                             "insufficient_context", "cited_pages", "cited_types", "gold_pages",
                             "answer_has_keys", "cites_gold_page", "correct_by_hand_0_1", "notes"])
            for q in data["questions"]:
                for name in pipelines:
                    pipeline = RAGPipeline(stores[name], retrievers[name], llm)
                    try:
                        r = pipeline.answer(lecture_id, q["question"])
                        pages = [s.page_number for s in r.sources]
                        kinds = [s.content_type for s in r.sources]
                        keys_ok = has_keys(r.answer, q["keys"]) and not r.insufficient_context
                        cites_ok = any(p in q["gold_pages"] for p in pages)
                        a = answers[name]
                        if q["answerable"]:
                            a["keys"] += keys_ok
                            a["cites"] += cites_ok
                        else:
                            a["declined"] += r.insufficient_context
                        row = [r.answer, r.insufficient_context, pages, kinds]
                        status = "insufficient" if r.insufficient_context else f"answered pages {pages}"
                    except LLMError as error:
                        answers[name]["errors"] += 1
                        keys_ok = cites_ok = ""
                        row = [f"ERROR: {error}", "", "", ""]
                        status = f"ERROR ({error})"
                    writer.writerow([q["id"], name, q["needs"], q["answerable"], q["question"], *row,
                                     q["gold_pages"], keys_ok, cites_ok, "", q.get("note", "")])
                    print(f"  {q['id']} {name:10} {status}")
                    time.sleep(LLM_PAUSE)

        print()
        for name, a in answers.items():
            print(f"{name:10} answers with all keys {a['keys']}/{len(answerable)} | cite a gold page "
                  f"{a['cites']}/{len(answerable)} | declined {a['declined']}/{len(unanswerable)} "
                  f"| LLM errors {a['errors']}")
        print(f"\nAnswers written to {out_path}")
        del stores, retrievers


if __name__ == "__main__":
    main()
