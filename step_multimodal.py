"""Tables, figures and OCR on top of the normal text pipeline."""

import logging

from rag.config import get_settings
from rag.vision import DescriptionCache, VisionService, describe_figures
from step_chunk import chunk_page_text
from step3_language import detect_language
from step_images import extract_images
from step_ocr import apply_ocr
from step_tables import extract_tables, table_to_chunks

logger = logging.getLogger(__name__)

DESCRIPTION_CHUNK_WORDS = 200
DESCRIPTION_OVERLAP = 30


def current_settings():
    """The settings this module uses (tests replace get_settings here)."""
    return get_settings()


def vision_deferred(settings=None) -> bool:
    """True when new figures are described by a background job (VISION_MODE=background)."""
    return (settings or get_settings()).vision_mode == "background"


def take_pending_figures(report: dict) -> list[dict]:
    """Remove the figures waiting for the vision model from a build_extra_chunks report."""
    images = report.get("images") or {}
    return images.pop("pending_figures", []) if isinstance(images, dict) else []


def apply_ocr_fallback(pdf_path: str, pages: list[dict], settings=None, ocr_func=None) -> dict:
    """OCR scanned pages in place (if OCR_ENABLED). Call right after build_clean_pages."""
    settings = settings or get_settings()
    if not settings.ocr_enabled:
        return {"status": "disabled"}
    return apply_ocr(pdf_path, pages, languages=settings.ocr_languages,
                     min_chars=settings.ocr_min_chars, dpi=settings.ocr_dpi,
                     tessdata_dir=settings.tessdata_dir, ocr_func=ocr_func,
                     engine=settings.ocr_engine, tesseract_cmd=settings.tesseract_cmd,
                     min_conf=settings.ocr_min_conf, min_words=settings.ocr_min_words)


def figure_to_chunks(figure: dict, lecture_id: str) -> list[dict]:
    """Chunks for ONE described figure. Undescribed or decorative figures give none."""
    analysis = figure.get("analysis") or {}
    if analysis.get("status") not in ("described", "cached") or analysis.get("kind") == "decorative":
        return []

    header = (f"Figure on page {figure['page_number']} ({analysis['kind']}). "
              f"Description of the lecture image, written by a vision model:")
    body = analysis["description"]
    if analysis.get("visible_text"):
        body += f"\nText visible in the image: {analysis['visible_text']}"
    if figure.get("caption"):
        body += f"\nText next to the image in the PDF: {figure['caption']}"

    parts = chunk_page_text(body, DESCRIPTION_CHUNK_WORDS, DESCRIPTION_OVERLAP)
    chunks = []
    for number, part in enumerate(parts, start=1):
        text = f"{header}\n{part}"
        chunks.append({
            "chunk_id": f"{lecture_id}_p{figure['page_number']:03d}_{figure['image_id']}_{number:02d}",
            "lecture_id": lecture_id,
            "page_number": figure["page_number"],
            "language": detect_language(text),
            "text": text,
            "word_count": len(text.split()),
            "content_type": "image_description",
            "extraction_method": f"vision:{analysis.get('model', 'unknown')}",
            "image_id": figure["image_id"],
            "image_kind": analysis["kind"],
            "image_source": figure["source"],
            "asset_path": figure["asset_path"],
        })
    return chunks


def build_extra_chunks(pdf_path: str, lecture_id: str, settings=None,
                       vision: VisionService | None = None,
                       cache: DescriptionCache | None = None,
                       defer_vision: bool = False) -> tuple[list[dict], dict]:
    """Table chunks + figure-description chunks for one lecture."""
    settings = settings or get_settings()
    chunks: list[dict] = []
    report: dict = {"tables": {"status": "disabled"}, "images": {"status": "disabled"}}

    # ---------- 1. Tables ----------
    tables = []
    if settings.tables_enabled:
        try:
            tables = extract_tables(pdf_path, settings.table_strategy, settings.table_layout_model)
            table_chunks = [c for t in tables for c in table_to_chunks(t, lecture_id, settings.table_max_words)]
            chunks += table_chunks
            report["tables"] = {"status": "done", "tables": len(tables), "chunks": len(table_chunks)}
        except Exception as error:
            logger.exception("Table extraction failed for %s", lecture_id)
            report["tables"] = {"status": "failed", "reason": repr(error)}

    # ---------- 2. Figures -> vision descriptions ----------
    if settings.images_enabled:
        try:
            boxes: dict[int, list] = {}
            for table in tables:
                boxes.setdefault(table["page_number"], []).append(table["bbox"])
            figures, image_report = extract_images(
                pdf_path, lecture_id, settings.assets_dir,
                min_side=settings.image_min_side, max_images=settings.image_max_per_lecture,
                max_side=settings.image_max_side, repeat_skip=settings.image_repeat_skip,
                table_boxes=boxes,
            )
            vision = vision or VisionService(settings)
            cache = cache or DescriptionCache(f"{settings.assets_dir}/_vision_cache")
            image_report["vision"] = describe_figures(figures, vision, cache, cache_only=defer_vision)
            figure_chunks = [c for f in figures for c in figure_to_chunks(f, lecture_id)]
            chunks += figure_chunks
            image_report.update(status="done", chunks=len(figure_chunks),
                                figures=[{k: f[k] for k in ("image_id", "page_number", "source")}
                                         | {"analysis": f["analysis"]["status"]} for f in figures])
            if defer_vision:
                image_report["pending_figures"] = [
                    {k: v for k, v in f.items() if k != "analysis"}
                    for f in figures if f["analysis"]["status"] == "pending"]
            report["images"] = image_report
        except Exception as error:
            logger.exception("Image extraction failed for %s", lecture_id)
            report["images"] = {"status": "failed", "reason": repr(error)}

    return chunks, report


def count_by_type(chunks: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in chunks:
        kind = chunk.get("content_type", "text")
        counts[kind] = counts.get(kind, 0) + 1
    return counts
