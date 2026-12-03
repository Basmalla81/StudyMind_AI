import pytest

from rag.vector_store import ModelMismatchError, VectorStore

from conftest import FakeEmbedder, make_chunks


def test_add_and_count(demo_store, demo_chunks):
    assert demo_store.count("demo") == len(demo_chunks)
    assert demo_store.has_lecture("demo")
    assert not demo_store.has_lecture("other")


def test_persistence_survives_reopen(tmp_path, demo_chunks):
    path = str(tmp_path / "db")
    VectorStore(path, FakeEmbedder()).index_lecture(demo_chunks)
    reopened = VectorStore(path, FakeEmbedder())
    assert reopened.count("demo") == len(demo_chunks)


def test_search_returns_original_page_numbers(demo_store, embedder, demo_chunks):
    pages = {c["chunk_id"]: c["page_number"] for c in demo_chunks}
    hits = demo_store.search("demo", embedder.embed_query("Pushdown Automaton stack Push Pop"), 5)
    assert hits[0].chunk_id == "demo_0018"
    for hit in hits:
        assert hit.page_number == pages[hit.chunk_id]   # page preserved exactly
        assert isinstance(hit.page_number, int)


def test_filter_by_lecture_id(store, embedder):
    store.index_lecture(make_chunks("lec_a", {1: "stack push pop automaton"}))
    store.index_lecture(make_chunks("lec_b", {7: "stack push pop automaton"}))
    hits = store.search("lec_a", embedder.embed_query("stack"), 5)
    assert [h.lecture_id for h in hits] == ["lec_a"]
    assert hits[0].page_number == 1


def test_reindex_does_not_duplicate(store, demo_chunks):
    store.index_lecture(demo_chunks)
    store.index_lecture(demo_chunks)
    assert store.count("demo") == len(demo_chunks)


def test_reindex_with_fewer_chunks_removes_stale_ones(store):
    store.index_lecture(make_chunks("lec", {1: "alpha beta gamma", 2: "delta epsilon", 3: "zeta eta"}))
    store.index_lecture(make_chunks("lec", {1: "alpha beta gamma"}))
    assert store.count("lec") == 1


def test_delete_lecture_only_removes_that_lecture(store):
    store.index_lecture(make_chunks("lec_a", {1: "one two three"}))
    store.index_lecture(make_chunks("lec_b", {1: "one two three"}))
    assert store.delete_lecture("lec_a") == 1
    assert store.count("lec_a") == 0
    assert store.count("lec_b") == 1
    assert store.delete_lecture("missing") == 0


def test_search_unknown_lecture_is_empty(store, embedder):
    assert store.search("nope", embedder.embed_query("anything"), 5) == []


def test_empty_chunks_are_skipped_and_all_empty_rejected(store):
    chunks = make_chunks("lec", {1: "real text here", 2: "   "})
    assert store.index_lecture(chunks) == 1
    with pytest.raises(ValueError):
        store.index_lecture(make_chunks("lec2", {1: "  "}))
    with pytest.raises(ValueError):
        store.index_lecture([])


def test_chunk_validation(store):
    with pytest.raises(ValueError):
        store.index_lecture([{"chunk_id": "x", "lecture_id": "l", "text": "no page"}])
    mixed = make_chunks("a", {1: "x y z"}) + make_chunks("b", {1: "x y z"})
    with pytest.raises(ValueError):
        store.index_lecture(mixed)


def test_model_mismatch_is_detected(tmp_path, demo_chunks):
    path = str(tmp_path / "db")
    VectorStore(path, FakeEmbedder()).index_lecture(demo_chunks)

    class OtherModel(FakeEmbedder):
        model_name = "another-model"

    with pytest.raises(ModelMismatchError):
        VectorStore(path, OtherModel())
