"""Evaluate the RAG chatbot on eval/demo_eval_set.json."""

import argparse
import csv
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from _common import ROOT, load_json, temp_store  # noqa: E402

from rag.retriever import Retriever  # noqa: E402

K = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall-only", action="store_true", help="skip the LLM")
    args = parser.parse_args()

    data = load_json("eval/demo_eval_set.json")
    chunks = load_json("demo_chunks.json")
    lecture_id = data["lecture_id"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store, embedder = temp_store(chunks, folder)
        retriever = Retriever(store, embedder)
        print(f"Model: {embedder.model_name} | gate: {retriever.max_distance} | margin: {retriever.margin}\n")

        answerable = [q for q in data["questions"] if q["answerable"]]
        unanswerable = [q for q in data["questions"] if not q["answerable"]]

        found = 0
        print(f"Recall@{K} (answerable questions)")
        for q in answerable:
            hits = retriever.search_all(lecture_id, q["question"], top_k=K)
            ids = [h.chunk_id for h in hits]
            ok = any(g in ids for g in q["gold_chunks"])
            found += ok
            print(f"  {'hit ' if ok else 'MISS'}  {q['id']}  best={hits[0].distance:.4f}  {q['question']}")

        rejected = 0
        print("\nRejection (unanswerable questions: no chunk under the threshold)")
        for q in unanswerable:
            kept = retriever.retrieve(lecture_id, q["question"], top_k=K)
            ok = not kept
            rejected += ok
            print(f"  {'ok  ' if ok else 'LEAK'}  {q['id']}  kept={len(kept)}  {q['question']}")

        # What actually reaches the LLM (after gate + margin).
        false_rejects = context_hits = 0
        for q in answerable:
            kept = retriever.retrieve(lecture_id, q["question"], top_k=K)
            false_rejects += not kept
            context_hits += any(h.chunk_id in q["gold_chunks"] for h in kept)

        print(f"\nRecall@{K}: {found}/{len(answerable)} = {found / len(answerable):.2%}")
        print(f"Rejection accuracy: {rejected}/{len(unanswerable)}")
        print(f"Answerable questions rejected by the threshold: {false_rejects}/{len(answerable)}")
        print(f"Gold chunk passed to the LLM (context recall): {context_hits}/{len(answerable)}")

        if args.recall_only:
            return

        from rag.llm_service import LLMError, LLMService
        from rag.rag_pipeline import RAGPipeline

        pipeline = RAGPipeline(store, retriever, LLMService())
        out_path = ROOT / "eval" / f"results_{date.today().isoformat()}.csv"
        failures = 0
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "question", "answerable", "reference_answer", "answer",
                             "insufficient_context", "cited_pages", "gold_pages_chunks",
                             "faithfulness_0_2", "correctness_0_2", "citation_ok_0_1", "clarity_0_2"])
            for q in data["questions"]:
                try:
                    r = pipeline.answer(lecture_id, q["question"])
                    row = [r.answer, r.insufficient_context, [s.page_number for s in r.sources]]
                    status = "insufficient" if r.insufficient_context else "answered"
                except LLMError as error:
                    row = [f"ERROR: {error}", "", ""]
                    status = f"ERROR ({error})"
                    failures += 1
                writer.writerow([q["id"], q["question"], q["answerable"], q["reference_answer"],
                                 *row, q["gold_chunks"], "", "", "", ""])
                print(f"  {q['id']}: {status}")
        print(f"\nAnswers written to {out_path}. Fill in the score columns by hand.")
        if failures:
            print(f"WARNING: {failures} LLM call(s) failed; those rows contain ERROR.")

        del pipeline, store


if __name__ == "__main__":
    main()
