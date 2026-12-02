"""Real embedding model tests (intfloat/multilingual-e5-base by default)."""

import math

import pytest

from rag.embeddings import EmbeddingError, get_embedder

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    try:
        return get_embedder()
    except EmbeddingError as error:
        pytest.skip(f"Embedding model not available: {error}")


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))   # vectors are normalized


def test_english_vector_shape_and_norm(model):
    v = model.embed_query("What is a finite automaton?")
    assert len(v) == model.dimension
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-3)


def test_arabic_text(model):
    v = model.embed_query("ما هي الحالة الابتدائية للمعالج؟")
    assert len(v) == model.dimension


def test_mixed_text(model):
    vectors = model.embed_passages(["الـ CPU ينتقل الي configuration جديد", "Pushdown automata use a stack"])
    assert len(vectors) == 2 and all(len(v) == model.dimension for v in vectors)


def test_cross_lingual_similarity(model):
    """An Arabic question should be closer to the matching English passage than to an unrelated one."""
    q = model.embed_query("ما هي الذاكرة المؤقتة في pushdown automaton؟")
    related, unrelated = model.embed_passages([
        "Pushdown Automata: stack. Push, Pop. Temporary memory",
        "Today is Saturday and the weather is sunny",
    ])
    assert cosine(q, related) > cosine(q, unrelated)


def test_tashkeel_is_normalized_like_lecture_text(model):
    """Questions get the same cleaning as chunks, so diacritics do not change the vector."""
    plain = model.embed_query("ما هي الحالة الابتدائية")
    with_tashkeel = model.embed_query("مَا هِيَ الحَالَةُ الابْتِدَائِيَّة")
    assert cosine(plain, with_tashkeel) > 0.99


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_or_invalid_text_rejected(model, bad):
    with pytest.raises(ValueError):
        model.embed_query(bad)
    with pytest.raises(ValueError):
        model.embed_passages([bad])


def test_empty_list_rejected(model):
    with pytest.raises(ValueError):
        model.embed_passages([])
