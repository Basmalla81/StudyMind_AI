from step1_extract import extract_pages
from step2_clean import build_clean_pages
from step3_language import add_language, detect_document_language
from step_chunk import build_chunks
from step_multimodal import apply_ocr_fallback, build_extra_chunks, vision_deferred


class LectureProcessingError(Exception):
    """Raised when a PDF cannot be processed (corrupted, protected, scanned)."""


def process_lecture(pdf_path: str, lecture_id: str, include_extras: bool = True,
                    defer_vision: bool | None = None) -> dict:
    """
    The ONE function Member 2 (backend) calls after saving the uploaded PDF.

    Returns:
        {
          "lecture_id":  str,
          "language":    "Arabic" | "English" | "Mixed" | "Unknown",
          "page_count":  int,
          "empty_pages": [page numbers with no text],
          "pages":  [{"page_number", "language", "text"}]   # for summary / quiz
          "chunks": [{"chunk_id", "lecture_id", "page_number",
                      "language", "text", "word_count"}]    # for RAG
          "multimodal": {...}    # what the table / image / OCR steps did
        }
    Text chunks are unchanged. With include_extras (default) the chunk list
    also holds table and figure-description chunks (they carry a
    "content_type"); pages without enough text are OCR'd if OCR_ENABLED.
    defer_vision (default: VISION_MODE=background): new figures are NOT
    described here; they are listed in multimodal["images"]["pending_figures"]
    for rag.vision_jobs.schedule (after the chunks are indexed).
    Raises LectureProcessingError with a message safe to show to the user.
    """

    try:
        pages = build_clean_pages(extract_pages(pdf_path))
    except Exception as error:
        raise LectureProcessingError(
            "Could not read the PDF. It may be corrupted or password-protected."
        ) from error

    # Optional OCR for scanned pages (never raises), then language detection.
    ocr_report = apply_ocr_fallback(pdf_path, pages)
    pages = add_language(pages)

    empty_pages = [p["page_number"] for p in pages if not p["cleaned_text"].strip()]

    if not pages or len(empty_pages) == len(pages):
        raise LectureProcessingError(
            "No extractable text found. This looks like a scanned PDF."
        )

    chunks = build_chunks(pages, lecture_id=lecture_id)
    multimodal = {"ocr": ocr_report}
    if include_extras:
        if defer_vision is None:
            defer_vision = vision_deferred()
        extra_chunks, extra_report = build_extra_chunks(pdf_path, lecture_id, defer_vision=defer_vision)
        chunks += extra_chunks
        multimodal.update(extra_report)

    return {
        "lecture_id": lecture_id,
        "language": detect_document_language(pages),
        "page_count": len(pages),
        "empty_pages": empty_pages,
        "pages": [
            {
                "page_number": p["page_number"],
                "language": p["language"],
                "text": p["cleaned_text"],
            }
            for p in pages
        ],
        "chunks": chunks,
        "multimodal": multimodal,
    }