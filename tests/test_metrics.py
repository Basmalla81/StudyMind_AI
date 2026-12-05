from evaluation import metrics as M


def test_retrieval_metrics():
    assert M.hit_at_k([9, 4, 1], {4}, 5) == 1.0
    assert M.hit_at_k([9, 8, 1, 2, 3, 4], {4}, 5) == 0.0
    assert M.recall_at_k([4, 9], {4, 5}, 5) == 0.5
    assert M.reciprocal_rank([9, 4], {4}) == 0.5
    c = M.citation_scores([4, 7], {4, 5})
    assert c["citation_precision"] == 0.5 and c["citation_recall"] == 0.5


def test_arabic_normalization_and_f1():
    assert M.normalize_text("الشَّبَكَةُ العصبيّة") == M.normalize_text("الشبكه العصبيه")
    assert M.token_f1("دالة التنشيط تضيف عدم الخطية", "دالة التنشيط تضيف عدم الخطية للشبكة") > 0.8
    assert M.token_f1("completely unrelated words", "supervised learning uses labeled data") == 0.0


def test_support_and_coverage():
    ctx = ["Supervised learning uses labeled data to train models."]
    assert M.support_ratio("Supervised learning uses labeled data", ctx) > 0.9
    assert M.support_ratio("Quantum computers use qubits", ctx) < 0.3
    assert M.key_point_coverage("It explains supervised learning with labeled data.", ["supervised learning uses labeled data"], 0.6) == 1.0


def test_question_validation():
    good = {"type": "MCQ", "text": "Q?", "options": ["a", "b", "c", "d"], "correct_answer": "B", "topic": "t", "source_page": 2}
    assert M.validate_question_structure(good) == []
    bad = dict(good, options=["a", "a", "c"], correct_answer="E")
    assert len(M.validate_question_structure(bad)) >= 3
    assert M.validate_question_structure({"type": "TF", "text": "x", "correct_answer": "maybe", "topic": "t", "source_page": 1})


def test_json_parse():
    assert M.parse_json('```json\n{"score": 0.5}\n```') == {"score": 0.5}
