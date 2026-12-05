import json

from evaluation.generate_testset import generate, spread


def fake_ask(prompt: str) -> str:
    if "NOT in the lecture" in prompt:
        return json.dumps({"questions": ["How do transformers work?", "Who won the 2018 World Cup?", "What is GPU cost?", "extra"]})
    if "key points" in prompt:
        return json.dumps({"key_points": ["supervised learning", "unsupervised learning"]})
    text = prompt.split("TEXT:", 1)[1]
    if "BADPAGE" in text:
        return json.dumps({"question": "Q?", "gold_answer": "completely invented answer about quantum rockets"})
    words = text.split("\n", 2)[-1].split()[:14]
    return "```json\n" + json.dumps({"question": "What does this say?", "gold_answer": " ".join(words)}) + "\n```"


def make_pages(n=8):
    base = "Supervised learning uses labeled data to train models that predict outputs for new inputs and measure error. "
    return {i: (base * 6 + f" page{i} detail") for i in range(1, n + 1)} | {9: "short"}


def test_generate_structure():
    out, stats = generate(make_pages(), fake_ask, 7, "en", "x.pdf", n_answerable=4, n_multi=2, n_unanswerable=3, n_keypoints=2)
    rag = out["rag"]
    ans = [r for r in rag if r["answerable"]]
    assert len(ans) == 6 and all(r["relevant_pages"] for r in ans)
    assert any(len(r["relevant_pages"]) == 2 and r["type"] == "multi_page" for r in ans)
    unans = [r for r in rag if not r["answerable"]]
    assert len(unans) == 3 and all(r["relevant_pages"] == [] for r in unans)
    assert out["summary"][0]["key_points"] and out["quiz"][0]["lecture_id"] == 7
    assert len({r["id"] for r in rag}) == len(rag)


def test_unsupported_answers_are_dropped():
    pages = make_pages()
    pages[3] = "BADPAGE " + pages[3]
    out, stats = generate(pages, fake_ask, 1, "en", n_answerable=8, n_multi=0, n_unanswerable=0, n_keypoints=0)
    assert stats["dropped_unsupported"] >= 1
    assert all(3 not in r["relevant_pages"] for r in out["rag"])


def test_spread():
    assert spread(list(range(10)), 3) == [0, 4, 9] or len(spread(list(range(10)), 3)) == 3
    assert spread([1, 2], 5) == [1, 2] and spread([], 3) == []
