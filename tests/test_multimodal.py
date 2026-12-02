"""Tables, figures (vision) and OCR fallback."""

import dataclasses
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

import rag.api as rag_api
import step_multimodal
import step_ocr
import upload_server
from processing import process_lecture
from rag.config import Settings
from rag.prompt_templates import format_sources
from rag.rag_pipeline import RAGPipeline
from rag.retriever import Retriever, RetrievedChunk
from rag.vision import (DescriptionCache, VisionService, VisionTimeoutError,
                        VisionUnsupportedError, _parse, describe_figures)
from scripts.make_multimodal_fixture import build_fixture
from step1_extract import extract_pages
from step2_clean import build_clean_pages
from step3_language import add_language
from step_chunk import build_chunks
from step_images import extract_images
from step_tables import extract_tables, table_to_chunks

from conftest import FakeLLM

LECTURE = "fx"
CHART_TEXT = ("Bar chart of average waiting time in ms: FCFS 10.4, SJF 5.2, Round Robin 7.8. "
              "SJF has the lowest bar.")
DIAGRAM_TEXT = "State diagram: Waiting -> Ready (I/O or event completion); Running -> Waiting (I/O or event wait)."
OCR_TEXT = "Starvation and Aging\nThe solution is aging: the system gradually increases the priority of waiting processes."


@pytest.fixture(scope="session")
def fixture_pdf(tmp_path_factory):
    return str(build_fixture(tmp_path_factory.mktemp("pdf") / "lecture.pdf"))


class FakeVision:
    """Stands in for VisionService: answers by page, counts calls."""

    model = "fake-vision"

    def __init__(self, enabled=True, error=None, kind=None):
        self.enabled, self.error, self.kind, self.calls = enabled, error, kind, 0

    def available(self):
        return self.enabled

    def unavailable_reason(self):
        return "vision disabled (VISION_ENABLED=false)"

    def describe(self, png):
        self.calls += 1
        if self.error:
            raise self.error
        # The fake recognises the picture by its size, like a real model would by content.
        width = pymupdf.Pixmap(png).width
        is_chart = width < 800
        return {"kind": self.kind or ("chart" if is_chart else "diagram"),
                "description": CHART_TEXT if is_chart else DIAGRAM_TEXT, "visible_text": ""}


def fake_ocr(pdf_path, page_numbers, languages, dpi, tessdata):
    fake_ocr.calls.append((tuple(page_numbers), languages))
    return {n: OCR_TEXT for n in page_numbers}


fake_ocr.calls = []


def settings_for(tmp_path, **changes):
    return dataclasses.replace(Settings(assets_dir=str(tmp_path / "assets")), **changes)



def test_text_chunks_keep_the_old_format(fixture_pdf):
    pages = add_language(build_clean_pages(extract_pages(fixture_pdf)))
    chunks = build_chunks(pages, LECTURE)
    assert chunks and all(set(c) == {"chunk_id", "lecture_id", "page_number", "language", "text", "word_count"}
                          for c in chunks)
    assert [c["chunk_id"] for c in chunks][:2] == ["fx_0001", "fx_0002"]


def test_process_lecture_text_part_is_identical_with_and_without_extras(fixture_pdf):
    plain = process_lecture(fixture_pdf, LECTURE, include_extras=False)
    full = process_lecture(fixture_pdf, LECTURE)
    text_only = [c for c in full["chunks"] if "content_type" not in c]
    assert text_only == plain["chunks"]
    assert full["pages"] == plain["pages"]                 # summaries / quizzes see the same pages
    assert {c["content_type"] for c in full["chunks"] if "content_type" in c} == {"table"}  # vision off



def test_table_headers_cells_and_page(fixture_pdf):
    tables = extract_tables(fixture_pdf)
    first = tables[0]
    assert first["page_number"] == 3 and first["table_id"] == "p003_t1"
    assert first["header"] == ["Process", "Arrival Time (ms)", "Burst Time (ms)", "Priority"]
    assert first["rows"][1] == ["P2", "1", "4", "1"]
    assert first["rows"][2] == ["P3", "2", "9", ""]         # empty cell stays empty
    assert "Table 1" in first["caption"]


def test_small_table_is_one_markdown_chunk(fixture_pdf):
    chunk, = table_to_chunks(extract_tables(fixture_pdf)[0], LECTURE)
    assert chunk["chunk_id"] == "fx_p003_t1_01" and chunk["table_id"] == "fx_p003_t1"
    assert chunk["content_type"] == "table" and chunk["page_number"] == 3
    assert "| Process | Arrival Time (ms) | Burst Time (ms) | Priority |" in chunk["text"]
    assert "| P3 | 2 | 9 |  |" in chunk["text"]
    assert (chunk["row_start"], chunk["row_end"], chunk["row_count"]) == (1, 5, 5)


def test_large_table_is_split_by_rows_with_repeated_header(fixture_pdf):
    big = extract_tables(fixture_pdf)[1]
    assert big["page_number"] == 8 and len(big["rows"]) == 30
    assert big["header"] == ["Time slot (ms)", "Running process", "Queue position"]   # not the title line
    parts = table_to_chunks(big, LECTURE, max_words=120)
    assert len(parts) >= 2
    assert all(p["text"].count("| Time slot (ms) | Running process | Queue position |") == 1 for p in parts)
    assert parts[0]["row_start"] == 1 and parts[-1]["row_end"] == 30
    assert all(b["row_start"] == a["row_end"] + 1 for a, b in zip(parts, parts[1:]))
    assert all(p["word_count"] <= 120 for p in parts)
    assert "| 40-44 | P1 | 1 |" in "".join(p["text"] for p in parts)


def test_ragged_rows_are_padded_not_invented():
    table = {"table_id": "p001_t1", "page_number": 1, "caption": "",
             "header": ["A", "B", "C"], "rows": [["1", "", ""], ["2", "x", ""]]}
    chunk, = table_to_chunks(table, "lec")
    assert "| 1 |  |  |" in chunk["text"] and "| 2 | x |  |" in chunk["text"]


def test_one_column_layouts_are_not_tables():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(72, 72, 300, 200))                 # a frame, not a table
    page.insert_text((80, 100), "Just a framed note")
    from step_tables import tables_on_page
    assert tables_on_page(page, 1) == []



def test_figures_are_extracted_with_page_ids_and_assets(fixture_pdf, tmp_path):
    figures, report = extract_images(fixture_pdf, LECTURE, str(tmp_path))
    by_page = {f["page_number"]: f for f in figures}
    assert set(by_page) == {4, 5}
    assert by_page[4]["source"] == "embedded" and by_page[5]["source"] == "vector"
    assert report["skipped_repeated"] == 3          # the logo on pages 1, 2 and 6
    assert report["skipped_full_page"] == 1         # the scanned page 7 (OCR's job)
    for f in figures:
        assert f["image_id"].startswith("img_") and Path(f["asset_path"]).is_file()
        assert Path(f["asset_path"]).parent == tmp_path / LECTURE
    assert "Figure 1" in by_page[4]["caption"] and "Figure 2" in by_page[5]["caption"]


def test_figure_ids_are_stable_and_stale_assets_removed(fixture_pdf, tmp_path):
    first, _ = extract_images(fixture_pdf, LECTURE, str(tmp_path))
    stale = tmp_path / LECTURE / "img_old.png"
    stale.write_bytes(b"x")
    second, _ = extract_images(fixture_pdf, LECTURE, str(tmp_path))
    assert [f["image_id"] for f in first] == [f["image_id"] for f in second]
    assert not stale.exists()


def test_figure_limits_and_safe_paths(fixture_pdf, tmp_path):
    figures, report = extract_images(fixture_pdf, LECTURE, str(tmp_path), max_images=1)
    assert len(figures) == 1 and report["skipped_limit"] == 1
    figures, report = extract_images(fixture_pdf, LECTURE, str(tmp_path), min_side=5000)
    assert all(f["source"] == "vector" for f in figures) and report["skipped_small"] >= 1
    with pytest.raises(ValueError):
        extract_images(fixture_pdf, "../evil", str(tmp_path))



def test_described_figures_become_chunks_on_their_page(fixture_pdf, tmp_path):
    vision = FakeVision()
    chunks, report = step_multimodal.build_extra_chunks(
        fixture_pdf, LECTURE, settings_for(tmp_path), vision=vision, cache=DescriptionCache(str(tmp_path / "c")))
    images = [c for c in chunks if c["content_type"] == "image_description"]
    assert {c["page_number"] for c in images} == {4, 5}
    chart = next(c for c in images if c["page_number"] == 4)
    assert "10.4" in chart["text"] and chart["image_kind"] == "chart"
    assert chart["extraction_method"] == "vision:fake-vision" and chart["asset_path"].endswith(".png")
    assert report["images"]["vision"]["described"] == 2


def test_cached_descriptions_are_not_requested_again(fixture_pdf, tmp_path):
    cache = DescriptionCache(str(tmp_path / "cache"))
    vision = FakeVision()
    step_multimodal.build_extra_chunks(fixture_pdf, LECTURE, settings_for(tmp_path), vision=vision, cache=cache)
    assert vision.calls == 2
    again = FakeVision()
    chunks, report = step_multimodal.build_extra_chunks(fixture_pdf, LECTURE, settings_for(tmp_path),
                                                         vision=again, cache=cache)
    assert again.calls == 0 and report["images"]["vision"]["cached"] == 2
    assert sum(c["content_type"] == "image_description" for c in chunks) == 2


@pytest.mark.parametrize("vision,status", [
    (FakeVision(enabled=False), "skipped"),
    (FakeVision(error=VisionTimeoutError("slow")), "failed"),
])
def test_no_description_is_ever_made_up(fixture_pdf, tmp_path, vision, status):
    chunks, report = step_multimodal.build_extra_chunks(
        fixture_pdf, LECTURE, settings_for(tmp_path), vision=vision, cache=DescriptionCache(str(tmp_path / "c")))
    assert not [c for c in chunks if c["content_type"] == "image_description"]
    assert {f["analysis"] for f in report["images"]["figures"]} == {status}
    assert report["images"]["saved"] == 2                  # the assets are still kept
    assert report["tables"]["chunks"] == 3                 # tables are not affected


def test_decorative_figures_are_not_indexed(fixture_pdf, tmp_path):
    chunks, _ = step_multimodal.build_extra_chunks(
        fixture_pdf, LECTURE, settings_for(tmp_path), vision=FakeVision(kind="decorative"),
        cache=DescriptionCache(str(tmp_path / "c")))
    assert not [c for c in chunks if c["content_type"] == "image_description"]


def test_vision_service_detects_text_only_models():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": {"message": "messages[0].content must be a string"}})

    settings = Settings(vision_enabled=True, vision_api_key="k", vision_model="text-only")
    service = VisionService(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(VisionUnsupportedError):
        service.describe(b"png")
    assert not service.available() and "does not accept images" in service.unavailable_reason()
    figures = [{"sha256": "a", "image_id": "img_a", "page_number": 1, "asset_path": "x.png"}]
    report = describe_figures(figures, service, DescriptionCache("unused-dir-never-written"))
    assert len(calls) == 1 and report["skipped"] == 1     # no second request to that model


def test_vision_service_sends_image_and_parses_reply():
    def handler(request):
        body = request.read().decode()
        assert '"image_url"' in body and "data:image/png;base64," in body
        assert request.headers["Authorization"] == "Bearer vk"
        content = '<think>looking</think>{"kind": "chart", "description": "Bars A=1, B=2.", "visible_text": "A B"}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    settings = Settings(vision_enabled=True, vision_api_key="vk")
    service = VisionService(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert service.describe(b"png") == {"kind": "chart", "description": "Bars A=1, B=2.", "visible_text": "A B"}


def test_vision_needs_its_own_key():
    assert not VisionService(Settings(vision_enabled=True, llm_api_key="text-key")).available()
    with pytest.raises(ValueError):
        _parse('{"kind": "chart", "description": ""}')     # empty description is rejected



def test_only_image_pages_without_text_need_ocr(fixture_pdf):
    pages = build_clean_pages(extract_pages(fixture_pdf))
    assert step_ocr.pages_needing_ocr(fixture_pdf, pages, 30) == [7]


def test_ocr_fills_the_scanned_page_and_marks_it(fixture_pdf, tmp_path):
    fake_ocr.calls.clear()
    pages = build_clean_pages(extract_pages(fixture_pdf))
    report = step_multimodal.apply_ocr_fallback(
        fixture_pdf, pages, settings_for(tmp_path, ocr_enabled=True, ocr_languages="ara+eng"), ocr_func=fake_ocr)
    assert report["status"] == "done" and report["pages"] == [7]
    assert fake_ocr.calls == [((7,), "ara+eng")]
    chunks = build_chunks(add_language(pages), LECTURE)
    ocr_chunks = [c for c in chunks if c.get("content_type") == "ocr"]
    assert ocr_chunks and {c["page_number"] for c in ocr_chunks} == {7}
    assert "aging" in ocr_chunks[0]["text"]
    assert all("content_type" not in c for c in chunks if c["page_number"] != 7)


def test_ocr_is_off_by_default_and_failures_change_nothing(fixture_pdf, tmp_path):
    pages = build_clean_pages(extract_pages(fixture_pdf))
    before = [p["cleaned_text"] for p in pages]
    assert step_multimodal.apply_ocr_fallback(fixture_pdf, pages, settings_for(tmp_path)) == {"status": "disabled"}

    def broken(*args):
        raise RuntimeError("tesseract crashed")

    report = step_multimodal.apply_ocr_fallback(fixture_pdf, pages, settings_for(tmp_path, ocr_enabled=True),
                                                ocr_func=broken)
    assert report["status"] == "failed" and [p["cleaned_text"] for p in pages] == before


def test_missing_tesseract_or_language_pack_is_reported(fixture_pdf, tmp_path):
    pages = build_clean_pages(extract_pages(fixture_pdf))
    report = step_ocr.apply_ocr(fixture_pdf, pages, tessdata_dir=str(tmp_path / "nope"))
    assert report["status"] == "unavailable"
    (tmp_path / "tess").mkdir()
    (tmp_path / "tess" / "eng.traineddata").write_bytes(b"")
    assert step_ocr.available_languages("ara+eng", str(tmp_path / "tess")) == ["eng"]
    report = step_ocr.apply_ocr(fixture_pdf, pages, languages="ara", tessdata_dir=str(tmp_path / "tess"))
    assert report["status"] == "unavailable" and "ara" in report["reason"]


def test_fully_scanned_pdf_is_accepted_when_ocr_works(tmp_path, monkeypatch):
    pdf = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    src = pymupdf.open()
    src.new_page().insert_text((72, 72), "scanned text")
    png = src[0].get_pixmap(dpi=72).tobytes("png")
    page = doc.new_page()
    page.insert_image(page.rect, stream=png)
    doc.save(pdf)

    (tmp_path / "tess").mkdir()
    for lang in ("ara", "eng"):
        (tmp_path / "tess" / f"{lang}.traineddata").write_bytes(b"")
    monkeypatch.setattr(step_multimodal, "get_settings",
                        lambda: settings_for(tmp_path, ocr_enabled=True, ocr_engine="pymupdf",
                                             tessdata_dir=str(tmp_path / "tess")))
    monkeypatch.setattr(step_ocr, "tesseract_ocr", fake_ocr)
    result = process_lecture(str(pdf), "scan")
    assert result["empty_pages"] == [] and result["multimodal"]["ocr"]["pages"] == [1]
    assert result["chunks"][0]["content_type"] == "ocr" and result["chunks"][0]["page_number"] == 1



@pytest.fixture
def full_chunks(fixture_pdf, tmp_path):
    pages = build_clean_pages(extract_pages(fixture_pdf))
    step_multimodal.apply_ocr_fallback(fixture_pdf, pages, settings_for(tmp_path, ocr_enabled=True),
                                       ocr_func=fake_ocr)
    chunks = build_chunks(add_language(pages), LECTURE)
    extra, _ = step_multimodal.build_extra_chunks(fixture_pdf, LECTURE, settings_for(tmp_path),
                                                  vision=FakeVision(), cache=DescriptionCache(str(tmp_path / "c")))
    return chunks + extra


@pytest.mark.parametrize("question,page,kind", [
    ("Burst Time of process P3 Arrival Time Priority", 3, "table"),
    ("bar chart average waiting time SJF lowest bar", 4, "image_description"),
    ("diagram Waiting -> Ready I/O or event completion", 5, "image_description"),
    ("starvation aging increases the priority of waiting processes", 7, "ocr"),
])
def test_each_content_type_is_retrieved_with_its_original_page(store, embedder, full_chunks, question, page, kind):
    store.index_lecture(full_chunks)
    hits = Retriever(store, embedder, top_k=5, max_distance=2.0).retrieve(LECTURE, question)
    # The fake word-hash embedder also matches the flattened native text of the
    # same page, so the typed chunk must be among the 2 best, on the right page.
    assert hits[0].page_number == page
    assert any(h.content_type == kind and h.page_number == page for h in hits[:2])


def test_answer_cites_table_page_and_type(store, embedder, full_chunks):
    store.index_lecture(full_chunks)
    llm = FakeLLM({"answer": "P3 has a burst time of 9 ms.", "cited_sources": [1, 2, 99],
                   "insufficient_context": False})
    pipeline = RAGPipeline(store, Retriever(store, embedder, top_k=2, max_distance=2.0), llm, settings=Settings())
    response = pipeline.answer(LECTURE, "Burst Time of process P3 Arrival Time Priority")
    assert len(response.sources) == 2                      # [S99] was never given -> dropped
    source = next(s for s in response.sources if s.content_type == "table")
    assert (source.page_number, source.table_id) == (3, "fx_p003_t1")
    prompt = llm.calls[0][1][-1]["content"]
    assert "(page 3, table)" in prompt
    assert "figure description" in llm.calls[0][0]           # rule 8 in the system prompt


def test_source_labels_keep_old_format_for_text():
    text, _ = format_sources([RetrievedChunk("a", 2, "t", 0.1),
                              RetrievedChunk("b", 4, "d", 0.1, "image_description")], 10000)
    assert "[S1] (page 2)\n" in text and "[S2] (page 4, figure description)\n" in text


def test_multimodal_chunks_stay_inside_their_lecture(store, embedder, full_chunks):
    store.index_lecture(full_chunks)
    other = [dict(c, lecture_id="other", chunk_id=c["chunk_id"].replace("fx_", "other_", 1))
             for c in full_chunks if c.get("content_type") == "table"]
    store.index_lecture(other)
    hits = Retriever(store, embedder, max_distance=2.0).retrieve("other", "bar chart SJF waiting time")
    assert hits and all(h.chunk_id.startswith("other_") for h in hits)


def test_reindex_has_no_duplicates_and_skips_unchanged_content(store, full_chunks):
    calls = []
    original = store.embedder.embed_passages
    store.embedder.embed_passages = lambda texts: calls.append(len(texts)) or original(texts)
    n = store.index_lecture(full_chunks)
    assert store.index_lecture(full_chunks) == n and store.count(LECTURE) == n
    assert calls == [n]                                     # second run: nothing re-embedded
    store.index_lecture(full_chunks[:-1])                   # content changed -> rebuilt
    assert store.count(LECTURE) == n - 1 and len(calls) == 2


def test_upload_and_delete_through_the_api(fixture_pdf, store, embedder, tmp_path, monkeypatch):
    monkeypatch.setattr(rag_api, "get_vector_store", lambda: store)
    monkeypatch.setattr(upload_server, "UPLOAD_DIR", tmp_path)
    settings = settings_for(tmp_path)
    monkeypatch.setattr(step_multimodal, "get_settings", lambda: settings)
    monkeypatch.setattr(rag_api, "get_settings", lambda: settings)
    client = TestClient(upload_server.app)

    with open(fixture_pdf, "rb") as f:
        r = client.post("/api/lectures", files={"file": ("os.pdf", f, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    rag_index = body["rag_index"]
    assert rag_index["indexed"] and rag_index["content_types"]["table"] == 3
    assert rag_index["multimodal"]["images"]["saved"] == 2      # kept, but not described (vision off)
    assert 7 in body["empty_pages"]                               # OCR off: scanned page stays empty
    assets = tmp_path / "assets" / body["lecture_id"]
    assert len(list(assets.glob("*.png"))) == 2

    assert client.delete(f"/api/lectures/{body['lecture_id']}/index").status_code == 200
    assert not assets.exists() and store.count(body["lecture_id"]) == 0



def _borderless_page():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Table 3: Activation functions", fontsize=11)
    rows = [["Function", "Range", "Derivative"], ["Sigmoid", "(0, 1)", "s(1 - s)"],
            ["Tanh", "(-1, 1)", "1 - t^2"], ["ReLU", "[0, inf)", "0 or 1"], ["Linear", "any value", "1"]]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_text((72 + 140 * c, 110 + 20 * r), value, fontsize=10)
    return doc, page


def test_borderless_table_is_found_by_the_auto_fallback():
    from step_tables import tables_on_page
    doc, page = _borderless_page()
    assert tables_on_page(page, 1, "lines") == []
    table, = tables_on_page(page, 1, "auto")
    assert table["strategy"] == "text" and table["header"] == ["Function", "Range", "Derivative"]
    assert table["rows"][2] == ["ReLU", "[0, inf)", "0 or 1"]
    assert "Activation functions" in table["caption"]
    chunk, = table_to_chunks(table, "lec")
    assert chunk["extraction_method"] == "pymupdf_find_tables:text"


def test_auto_prefers_ruled_tables(fixture_pdf):
    tables = extract_tables(fixture_pdf, "auto")
    assert [(t["page_number"], t["strategy"]) for t in tables] == [(3, "lines"), (8, "lines")]


def test_bullet_lists_and_prose_are_not_borderless_tables():
    from step_tables import plausible_text_table, plausible_ruled_table
    # Cut from real slides (validation lectures): bullet list split into columns.
    assert not plausible_text_table(["Analytical vs.", "Gra"],
                                    [["• Gradient descent:", "must"], ["• Analytical solution", ": no p"]])
    # Prose split mid-word into cells.
    assert not plausible_text_table(["Pe", "rc", "ept"], [["ro", "n", "rule"], ["le", "ar", "ning"]])
    # Tree diagram boxes joined by lines: mostly empty grid without a header.
    assert not plausible_ruled_table(["Machine Learning", "", ""],
                                     [["", "", ""], ["", "Unsupervised", ""], ["Supervised", "", ""]])
    # Sparse table WITH a full header (weights filled in step by step) is kept.
    assert plausible_ruled_table(["W0", "W1", "W2"], [["0.5", "0.5", "0.5"], ["", "", ""], ["", "", ""]])


def test_ocr_noise_is_not_used_as_page_text(fixture_pdf, tmp_path):
    pages = build_clean_pages(extract_pages(fixture_pdf))
    noise = lambda *args: {7: "e e -1 ij : 1 ; ® 0 ©"}
    report = step_multimodal.apply_ocr_fallback(fixture_pdf, pages, settings_for(tmp_path, ocr_enabled=True),
                                                ocr_func=noise)
    assert report["status"] == "no_text_found" and report["failed_pages"] == [7]
    assert "extraction_method" not in pages[6]


def test_tesseract_cli_tsv_keeps_confident_words(fixture_pdf, monkeypatch):
    tsv = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
           "5\t1\t1\t1\t1\t1\t0\t0\t1\t1\t95\tتعتبر\n"
           "5\t1\t1\t1\t1\t2\t0\t0\t1\t1\t91\tهذه\n"
           "5\t1\t1\t1\t1\t3\t0\t0\t1\t1\t12\t©ee\n"
           "5\t1\t1\t1\t2\t1\t0\t0\t1\t1\t88\t\u200fNeural\n")

    class Done:
        returncode, stdout, stderr = 0, tsv.encode("utf-8"), b""

    calls = []
    monkeypatch.setattr(step_ocr.subprocess, "run", lambda args, **kw: calls.append(args) or Done())
    text = step_ocr.tesseract_cli_ocr(fixture_pdf, [7], "ara+eng", 72, "tess", cmd="tesseract.exe")
    assert text == {7: "تعتبر هذه\nNeural"}                 # low-confidence and bidi marks dropped
    assert calls[0][calls[0].index("-l") + 1] == "ara+eng" and "--tessdata-dir" in calls[0]


def test_cli_engine_required_but_missing_is_reported(fixture_pdf, tmp_path):
    (tmp_path / "tess").mkdir()
    (tmp_path / "tess" / "eng.traineddata").write_bytes(b"")
    pages = build_clean_pages(extract_pages(fixture_pdf))
    report = step_ocr.apply_ocr(fixture_pdf, pages, languages="eng", tessdata_dir=str(tmp_path / "tess"),
                                engine="cli", tesseract_cmd=str(tmp_path / "missing.exe"))
    assert report["status"] == "unavailable" and "tesseract.exe" in report["reason"]



from rag import vision_jobs  # noqa: E402


def _index_without_figures(fixture_pdf, store, tmp_path, cache):
    """What the upload does in background mode: text + tables now, figures pending."""
    settings = settings_for(tmp_path, vision_enabled=True, vision_api_key="k")
    pages = add_language(build_clean_pages(extract_pages(fixture_pdf)))
    chunks = build_chunks(pages, LECTURE)
    extra, report = step_multimodal.build_extra_chunks(fixture_pdf, LECTURE, settings, vision=FakeVision(),
                                                       cache=cache, defer_vision=True)
    store.index_lecture(chunks + extra)
    return settings, extra, step_multimodal.take_pending_figures(report), report


def _types(store):
    result = store._collection.get(where={"lecture_id": LECTURE}, include=["metadatas"])
    counts = {}
    for meta in result["metadatas"]:
        counts[meta.get("content_type", "text")] = counts.get(meta.get("content_type", "text"), 0) + 1
    return counts


def test_deferred_mode_indexes_text_and_tables_without_calling_vision(fixture_pdf, store, tmp_path):
    vision = FakeVision()
    cache = DescriptionCache(str(tmp_path / "c"))
    settings = settings_for(tmp_path)
    extra, report = step_multimodal.build_extra_chunks(fixture_pdf, LECTURE, settings, vision=vision,
                                                       cache=cache, defer_vision=True)
    assert vision.calls == 0
    assert {c["content_type"] for c in extra} == {"table"}
    assert report["images"]["vision"]["pending"] == 2
    pending = step_multimodal.take_pending_figures(report)
    assert {f["page_number"] for f in pending} == {4, 5} and "pending_figures" not in report["images"]


def test_background_job_adds_figure_chunks_and_keeps_the_rest(fixture_pdf, store, tmp_path):
    cache = DescriptionCache(str(tmp_path / "c"))
    settings, _, pending, _ = _index_without_figures(fixture_pdf, store, tmp_path, cache)
    before = _types(store)
    assert "image_description" not in before

    job = vision_jobs.schedule(LECTURE, pending, settings=settings, store=store, vision=FakeVision(),
                               cache=cache, wait=True)
    assert job["status"] == "done" and job["described"] == 2 and job["chunks_indexed"] == 2
    after = _types(store)
    assert after["image_description"] == 2
    assert {k: v for k, v in after.items() if k != "image_description"} == before   # text/tables untouched

    hits = Retriever(store, store.embedder, max_distance=2.0).retrieve(LECTURE, CHART_TEXT)
    assert any(h.content_type == "image_description" and h.page_number == 4 for h in hits)

    # Saved status survives a restart; a job that was still running reads "interrupted".
    vision_jobs.cancel(LECTURE)
    assert vision_jobs.status(LECTURE, settings)["status"] == "done"
    path = tmp_path / "assets" / LECTURE / "vision_job.json"
    path.write_text(path.read_text().replace('"done"', '"running"'))
    assert vision_jobs.status(LECTURE, settings)["status"] == "interrupted"


def test_cached_figures_are_indexed_at_once_and_merged_with_the_job(fixture_pdf, store, tmp_path):
    cache = DescriptionCache(str(tmp_path / "c"))
    settings = settings_for(tmp_path)
    figures, _ = extract_images(fixture_pdf, LECTURE, str(tmp_path / "pre"))
    chart = next(f for f in figures if f["page_number"] == 4)
    cache.put(chart["sha256"], FakeVision.model, {"kind": "chart", "description": CHART_TEXT, "visible_text": ""})

    settings, extra, pending, report = _index_without_figures(fixture_pdf, store, tmp_path, cache)
    assert report["images"]["vision"]["cached"] == 1 and [f["page_number"] for f in pending] == [5]
    assert _types(store)["image_description"] == 1                    # chart: indexed immediately
    vision_jobs.schedule(LECTURE, pending, settings=settings, store=store, vision=FakeVision(),
                         cache=cache, wait=True)
    assert _types(store)["image_description"] == 2                    # + diagram, chart kept


def test_superseded_or_deleted_lecture_is_never_written(fixture_pdf, store, tmp_path):
    cache = DescriptionCache(str(tmp_path / "c"))
    settings, _, pending, _ = _index_without_figures(fixture_pdf, store, tmp_path, cache)

    class DeletesMidway(FakeVision):
        def describe(self, png):
            vision_jobs.cancel(LECTURE)              # e.g. DELETE /index while the job runs
            return super().describe(png)

    job = vision_jobs.schedule(LECTURE, pending, settings=settings, store=store, vision=DeletesMidway(),
                               cache=DescriptionCache(str(tmp_path / "c2")), wait=True)
    assert job["status"] == "superseded" and "image_description" not in _types(store)

    store.delete_lecture(LECTURE)
    job = vision_jobs.schedule(LECTURE, pending, settings=settings, store=store, vision=FakeVision(),
                               cache=DescriptionCache(str(tmp_path / "c3")), wait=True)
    assert job["status"] == "superseded" and store.count(LECTURE) == 0


def test_failed_descriptions_are_counted_not_indexed(fixture_pdf, store, tmp_path):
    cache = DescriptionCache(str(tmp_path / "c"))
    settings, _, pending, _ = _index_without_figures(fixture_pdf, store, tmp_path, cache)
    job = vision_jobs.schedule(LECTURE, pending, settings=settings, store=store,
                               vision=FakeVision(error=VisionTimeoutError("slow")), cache=cache, wait=True)
    assert job["status"] == "done" and job["failed"] == 2 and job["chunks_indexed"] == 0
    assert "image_description" not in _types(store)


def test_upload_returns_before_vision_and_status_endpoint_reports_it(fixture_pdf, store, tmp_path, monkeypatch):
    settings = settings_for(tmp_path, vision_enabled=True, vision_api_key="k", vision_mode="background")
    monkeypatch.setattr(step_multimodal, "get_settings", lambda: settings)
    monkeypatch.setattr(rag_api, "get_vector_store", lambda: store)
    monkeypatch.setattr(upload_server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(step_multimodal, "VisionService", lambda s: FakeVision())
    fake = FakeVision()
    monkeypatch.setattr(vision_jobs, "VisionService", lambda s: fake)
    import rag.vector_store as vs
    monkeypatch.setattr(vs, "get_vector_store", lambda: store)
    client = TestClient(upload_server.app)

    with open(fixture_pdf, "rb") as f:
        body = client.post("/api/lectures", files={"file": ("os.pdf", f, "application/pdf")}).json()
    lecture = body["lecture_id"]
    vision = body["rag_index"]["multimodal"]["images"]["vision"]
    assert body["rag_index"]["indexed"] and vision["pending"] == 2
    assert vision["job"]["status"] in ("queued", "running", "done")
    assert body["rag_index"]["content_types"].get("image_description", 0) == 0   # not yet

    vision_jobs._executor.submit(lambda: None).result(timeout=60)                 # wait for the worker
    status = client.get(f"/api/lectures/{lecture}/vision").json()
    assert status["status"] == "done" and status["chunks_indexed"] == 2 and fake.calls == 2
    assert client.get("/api/lectures/unknown_id/vision").json()["status"] == "none"
    assert client.delete(f"/api/lectures/{lecture}/index").status_code == 200


def test_vision_retries_rate_limits_with_retry_after(monkeypatch):
    import rag.vision as vision_mod
    waits = []
    monkeypatch.setattr(vision_mod.time, "sleep", waits.append)
    ok = '{"kind": "chart", "description": "Bars.", "visible_text": ""}'
    replies = iter([httpx.Response(429, headers={"retry-after": "8.5"}, json={}),
                    httpx.Response(429, headers={"retry-after": "30"}, json={}),
                    httpx.Response(200, json={"choices": [{"message": {"content": ok}}]})])
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(replies)))
    service = VisionService(Settings(vision_enabled=True, vision_api_key="k", vision_max_retries=4),
                            http_client=client)
    assert service.describe(b"png")["description"] == "Bars."
    assert waits == [8.5, 30.0]

    always = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429, json={})))
    from rag.vision import VisionUpstreamError
    with pytest.raises(VisionUpstreamError):
        VisionService(Settings(vision_enabled=True, vision_api_key="k", vision_max_retries=1),
                      http_client=always).describe(b"png")


GROQ_TPD_429 = ('{"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_x` '
                'service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198517, Requested 2537. '
                'Please try again in 7m35.328s.","type":"tokens","code":"rate_limit_exceeded"}}')


def test_daily_quota_429_fails_fast_without_retrying(monkeypatch):
    import rag.vision as vision_mod
    from rag.vision import VisionQuotaError
    waits, calls = [], []
    monkeypatch.setattr(vision_mod.time, "sleep", waits.append)

    def handler(request):
        calls.append(1)
        return httpx.Response(429, text=GROQ_TPD_429)

    service = VisionService(Settings(vision_enabled=True, vision_api_key="k", vision_max_retries=4),
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(VisionQuotaError) as caught:
        service.describe(b"png")
    assert calls == [1] and waits == []                       # one request, no 30 s retries
    assert round(caught.value.retry_after) == 455 and "8 min" in str(caught.value)

    # A long Retry-After header alone also means "quota", not "retry soon".
    long_wait = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(429, headers={"retry-after": "600"}, json={})))
    with pytest.raises(VisionQuotaError):
        VisionService(Settings(vision_enabled=True, vision_api_key="k"), http_client=long_wait).describe(b"png")


def test_per_minute_429_in_milliseconds_is_retried_not_quota(monkeypatch):
    # Real run, 2026-12-01: "try again in 330ms" was read as 330 minutes and stopped the job.
    import rag.vision as vision_mod
    from rag.vision import _quota_wait
    tpm = ('{"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_x` '
           'service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 5298, Requested 3014. '
           'Please try again in 2.334s. Need more tokens? Upgrade to Dev Tier today at '
           'https://console.groq.com/settings/billing","type":"tokens","code":"rate_limit_exceeded"}}')
    assert _quota_wait(httpx.Response(429, text=tpm)) is None
    assert _quota_wait(httpx.Response(429, text=tpm.replace("2.334s", "330ms"))) is None
    assert round(_quota_wait(httpx.Response(429, text=GROQ_TPD_429))) == 455
    assert _quota_wait(httpx.Response(429, text="Please try again in 1h2m3s")) == 3723

    waits, calls = [], []
    monkeypatch.setattr(vision_mod.time, "sleep", waits.append)
    replies = [httpx.Response(429, text=tpm.replace("2.334s", "330ms"))]

    def handler(request):
        calls.append(1)
        return replies.pop(0) if replies else httpx.Response(200, json={"choices": [{"message": {
            "content": '{"kind": "chart", "description": "A sigmoid curve."}'}}]})

    service = VisionService(Settings(vision_enabled=True, vision_api_key="k", vision_max_retries=4),
                            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert service.describe(b"png")["kind"] == "chart" and len(calls) == 2


def test_quota_defers_remaining_figures_and_job_reports_it(fixture_pdf, store, tmp_path):
    from rag.vision import VisionQuotaError

    class QuotaAfterOne(FakeVision):
        def describe(self, png):
            if self.calls >= 1:
                self.calls += 1
                raise VisionQuotaError("The vision provider's quota is used up; try again in about 8 min.",
                                       retry_after=455.3)
            return super().describe(png)

    cache = DescriptionCache(str(tmp_path / "c"))
    settings, _, pending, _ = _index_without_figures(fixture_pdf, store, tmp_path, cache)
    extra = dict(pending[-1], image_id="img_extra", sha256="0" * 64)    # a third, uncached figure
    vision = QuotaAfterOne()
    job = vision_jobs.schedule(LECTURE, pending + [extra], settings=settings, store=store,
                               vision=vision, cache=cache, wait=True)
    assert vision.calls == 2                                  # stopped after the first quota error
    assert job["status"] == "quota_exhausted" and job["described"] == 1
    assert job["deferred"] == 2 and job["failed"] == 0 and job["done"] == 3
    assert job["retry_after_seconds"] == 455 and "quota" in job["error"]
    assert _types(store)["image_description"] == 1            # the finished one is indexed
    assert [f["analysis"]["status"] for f in pending + [extra]] == ["described", "deferred", "deferred"]
    assert vision_jobs.status(LECTURE, settings)["status"] == "quota_exhausted"

    # Later (quota reset): the described figure comes from the cache, only the rest are sent.
    later = FakeVision()
    job = vision_jobs.schedule(LECTURE, pending + [extra], settings=settings, store=store,
                               vision=later, cache=cache, wait=True)
    assert job["status"] == "done" and job["cached"] == 1 and later.calls == 2
