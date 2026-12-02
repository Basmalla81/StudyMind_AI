"""Retriever logic with the fake embedder."""

from rag.retriever import Retriever

from conftest import make_chunks


def test_english_question_finds_right_page(demo_store, embedder):
    r = Retriever(demo_store, embedder, top_k=5, max_distance=0.9)
    hits = r.retrieve("demo", "Which machine uses Random Access Memory?")
    assert hits and hits[0].chunk_id == "demo_0019"
    assert hits[0].page_number == 20


def test_arabic_question_finds_arabic_chunk(demo_store, embedder):
    r = Retriever(demo_store, embedder, top_k=5, max_distance=0.95)
    hits = r.retrieve("demo", "ماذا يحدث بعد مرور وحدة زمن من زمن المعالجة")
    assert hits and hits[0].chunk_id == "demo_0009"
    assert hits[0].page_number == 10


def test_irrelevant_question_is_rejected_by_threshold(demo_store, embedder):
    r = Retriever(demo_store, embedder, top_k=5, max_distance=0.9)
    assert r.search_all("demo", "chocolate cake recipe")          # always k nearest ...
    assert r.retrieve("demo", "chocolate cake recipe") == []      # ... but none is evidence


class _StubStore:
    """Returns fixed distances, to test the gate + margin rule exactly."""

    def __init__(self, distances):
        self.distances = distances

    def search(self, lecture_id, vector, top_k):
        from rag.vector_store import SearchHit
        return [SearchHit(f"c{i}", lecture_id, i + 1, "English", "t", d)
                for i, d in enumerate(self.distances[:top_k])]


def test_gate_rejects_when_best_hit_is_too_far(embedder):
    r = Retriever(_StubStore([0.22, 0.23]), embedder, max_distance=0.215, margin=0.03)
    assert r.retrieve("x", "q") == []


def test_margin_keeps_near_neighbours_of_a_passing_best_hit(embedder):
    # The case that motivated the margin: best 0.211 passes, answer chunk at 0.217.
    # Limit = max(0.215, 0.211 + 0.03) = 0.241, so 0.240 stays and 0.250 goes.
    r = Retriever(_StubStore([0.211, 0.217, 0.240, 0.250]), embedder, max_distance=0.215, margin=0.03)
    assert [h.chunk_id for h in r.retrieve("x", "q")] == ["c0", "c1", "c2"]


def test_margin_never_drops_chunks_under_the_threshold(embedder):
    # Best is very close (0.05); 0.20 is still under the threshold and must be kept.
    r = Retriever(_StubStore([0.05, 0.20, 0.30]), embedder, max_distance=0.215, margin=0.03)
    assert [h.chunk_id for h in r.retrieve("x", "q")] == ["c0", "c1"]


def test_top_k_is_respected(demo_store, embedder):
    r = Retriever(demo_store, embedder, top_k=3, max_distance=2.0)
    assert len(r.retrieve("demo", "memory automata")) == 3
    assert len(r.retrieve("demo", "memory automata", top_k=1)) == 1


def test_scores_sorted_and_consistent(demo_store, embedder):
    r = Retriever(demo_store, embedder, top_k=5, max_distance=2.0)
    hits = r.retrieve("demo", "Turing Machine power")
    distances = [h.distance for h in hits]
    assert distances == sorted(distances)
    for h in hits:
        assert abs(h.score - (1 - h.distance)) < 1e-3


def test_empty_results_for_unknown_lecture(demo_store, embedder):
    r = Retriever(demo_store, embedder, max_distance=2.0)
    assert r.retrieve("not_indexed", "Turing Machine") == []


def test_lecture_isolation(store, embedder):
    store.index_lecture(make_chunks("math", {3: "matrix determinant eigenvalue"}))
    store.index_lecture(make_chunks("bio", {9: "cell membrane mitochondria"}))
    r = Retriever(store, embedder, top_k=5, max_distance=2.0)
    hits = r.retrieve("math", "mitochondria cell membrane")
    assert all(h.chunk_id.startswith("math_") for h in hits)
