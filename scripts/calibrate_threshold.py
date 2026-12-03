"""Choose RAG_MAX_DISTANCE from data instead of guessing."""

import tempfile

from _common import load_json, temp_store

from rag.retriever import Retriever


def best_distance(retriever, lecture_id, question):
    hits = retriever.search_all(lecture_id, question, top_k=5)
    return hits[0].distance, [h.chunk_id for h in hits]


def main():
    data = load_json("eval/calibration_set.json")
    chunks = load_json("demo_chunks.json")
    lecture_id = data["lecture_id"]

    # ignore_cleanup_errors: on Windows Chroma may still hold its SQLite file.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store, embedder = temp_store(chunks, folder)
        retriever = Retriever(store, embedder)
        print(f"Model: {embedder.model_name}\n")

        relevant = []
        print("ON-TOPIC questions (best distance, gold chunk in top 5?)")
        for item in data["relevant"]:
            d, ids = best_distance(retriever, lecture_id, item["question"])
            hit = any(g in ids for g in item["gold_chunks"])
            relevant.append(d)
            print(f"  {d:.4f}  {'yes' if hit else 'NO '}  {item['question']}")

        irrelevant = []
        print("\nOFF-TOPIC questions (best distance)")
        for question in data["irrelevant"]:
            d, _ = best_distance(retriever, lecture_id, question)
            irrelevant.append(d)
            print(f"  {d:.4f}       {question}")

        del store   # release the Chroma files before the temp folder is removed

    worst_relevant, best_irrelevant = max(relevant), min(irrelevant)
    print(f"\nLargest on-topic distance : {worst_relevant:.4f}")
    print(f"Smallest off-topic distance: {best_irrelevant:.4f}")

    if worst_relevant < best_irrelevant:
        threshold = (worst_relevant + best_irrelevant) / 2
        print(f"The groups are separated. Suggested RAG_MAX_DISTANCE = {threshold:.3f} (midpoint)")
    else:
        candidates = sorted(set(relevant + irrelevant))
        def errors(t):
            return sum(d > t for d in relevant) + sum(d <= t for d in irrelevant)
        threshold = min(candidates, key=errors)
        print(f"The groups OVERLAP. Fewest mistakes ({errors(threshold)}) at "
              f"RAG_MAX_DISTANCE = {threshold:.3f}")


if __name__ == "__main__":
    main()
