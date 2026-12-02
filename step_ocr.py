"""OCR fallback for scanned / image-only pages (optional, OCR_ENABLED=true)."""

import csv
import io
import logging
import re
import shutil
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import pymupdf

from step1_extract import _is_arabic, _page_text_by_rows
from step2_clean import clean_text

logger = logging.getLogger(__name__)


def find_tessdata(tessdata_dir: str = "") -> str | None:
    """The tessdata folder, or None when Tesseract is not installed."""
    if tessdata_dir:
        return tessdata_dir if Path(tessdata_dir).is_dir() else None
    try:
        return pymupdf.get_tessdata()
    except Exception:
        return None


DEFAULT_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
WORD = re.compile(r"[^\W\d_]{2,}")          # at least 2 letters (any script)
BIDI_MARKS = re.compile("[\u200e\u200f\u202a-\u202e]")


def find_tesseract_cmd(cmd: str = "") -> str | None:
    """Path of tesseract.exe: TESSERACT_CMD, then PATH, then the default install folder."""
    if cmd:
        return cmd if Path(cmd).is_file() else None
    found = shutil.which("tesseract")
    if found:
        return found
    return str(DEFAULT_TESSERACT) if DEFAULT_TESSERACT.is_file() else None


def count_real_words(text: str) -> int:
    return sum(1 for token in text.split() if WORD.search(token))


def available_languages(languages: str, tessdata: str) -> list[str]:
    """Keep only the requested languages whose .traineddata file exists."""
    wanted = [lang.strip() for lang in languages.split("+") if lang.strip()]
    return [lang for lang in wanted if (Path(tessdata) / f"{lang}.traineddata").is_file()]


def pages_needing_ocr(pdf_path: str, pages: list[dict], min_chars: int) -> list[int]:
    """Page numbers with too little native text that show at least one image."""
    short = {p["page_number"] for p in pages if len(p["cleaned_text"].strip()) < min_chars}
    if not short:
        return []
    result = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            if page_number in short and page.get_images():
                result.append(page_number)
    return result


def tesseract_ocr(pdf_path: str, page_numbers: list[int], languages: str,
                  dpi: int, tessdata: str) -> dict[int, str]:
    """{page_number: raw OCR text}. A page that fails is simply left out."""
    texts = {}
    with pymupdf.open(pdf_path) as document:
        for page_number in page_numbers:
            page = document[page_number - 1]
            try:
                textpage = page.get_textpage_ocr(language=languages, dpi=dpi,
                                                 full=True, tessdata=tessdata)
                text = page.get_text("text", textpage=textpage)
                if _is_arabic(text):                   # same RTL row rebuild as step1
                    text = _page_text_by_rows(page, textpage=textpage)
                texts[page_number] = text
            except Exception as error:
                logger.warning("OCR failed on page %d: %r", page_number, error)
    return texts


def tesseract_cli_ocr(pdf_path: str, page_numbers: list[int], languages: str,
                      dpi: int, tessdata: str, *, cmd: str, min_conf: float = 60,
                      timeout: float = 120) -> dict[int, str]:
    """Render each page to PNG and run tesseract.exe with TSV output."""
    texts = {}
    with pymupdf.open(pdf_path) as document, tempfile.TemporaryDirectory() as folder:
        for page_number in page_numbers:
            image = Path(folder) / f"page_{page_number}.png"
            try:
                document[page_number - 1].get_pixmap(dpi=dpi).save(str(image))
                result = subprocess.run(
                    [cmd, str(image), "stdout", "--tessdata-dir", tessdata, "-l", languages,
                     "--psm", "3", "-c", "tessedit_create_tsv=1"],
                    capture_output=True, timeout=timeout, check=False)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.decode("utf-8", "replace")[-200:])
            except Exception as error:
                logger.warning("OCR failed on page %d: %r", page_number, error)
                continue

            lines: dict[tuple, list[str]] = {}
            table = csv.DictReader(io.StringIO(result.stdout.decode("utf-8", "replace")),
                                   delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in table:
                word = BIDI_MARKS.sub("", (row.get("text") or "")).strip()
                if row.get("level") != "5" or not word:
                    continue
                try:
                    confident = float(row["conf"]) >= min_conf
                except (KeyError, ValueError):
                    confident = False
                if confident:
                    key = (row["block_num"], row["par_num"], row["line_num"])
                    lines.setdefault(key, []).append(word)
            texts[page_number] = "\n".join(" ".join(words) for words in lines.values())
    return texts


def apply_ocr(pdf_path: str, pages: list[dict], *, languages: str = "ara+eng",
              min_chars: int = 30, dpi: int = 300, tessdata_dir: str = "",
              ocr_func=None, engine: str = "auto", tesseract_cmd: str = "",
              min_conf: float = 60, min_words: int = 5) -> dict:
    """OCR the pages that need it and put the cleaned text into them."""
    report = {"status": "not_needed", "pages": [], "failed_pages": [], "languages": None}
    try:
        candidates = pages_needing_ocr(pdf_path, pages, min_chars)
    except Exception as error:
        logger.warning("Could not check pages for OCR: %r", error)
        report["status"] = "failed"
        return report
    if not candidates:
        return report

    tessdata = None
    if ocr_func is None:
        tessdata = find_tessdata(tessdata_dir)
        if not tessdata:
            report.update(status="unavailable", reason="Tesseract is not installed",
                          failed_pages=candidates)
            return report
        langs = available_languages(languages, tessdata)
        if not langs:
            report.update(status="unavailable", failed_pages=candidates,
                          reason=f"no language pack for '{languages}' in {tessdata}")
            return report
        languages = "+".join(langs)
        cmd = find_tesseract_cmd(tesseract_cmd) if engine in ("auto", "cli") else None
        if cmd:
            ocr_func = partial(tesseract_cli_ocr, cmd=cmd, min_conf=min_conf)
            report["engine"] = "tesseract-cli"
        elif engine == "cli":
            report.update(status="unavailable", failed_pages=candidates,
                          reason="tesseract.exe not found (TESSERACT_CMD)")
            return report
        else:
            ocr_func = tesseract_ocr
            report["engine"] = "pymupdf"

    report["languages"] = languages
    try:
        texts = ocr_func(pdf_path, candidates, languages, dpi, tessdata)
    except Exception as error:
        logger.warning("OCR failed: %r", error)
        report.update(status="failed", reason=str(error), failed_pages=candidates)
        return report

    by_number = {p["page_number"]: p for p in pages}
    for page_number in candidates:
        cleaned = clean_text(texts.get(page_number) or "")
        page = by_number[page_number]
        # Enough real words (not photo noise) and more than the native text.
        if (count_real_words(cleaned) >= min_words
                and len(cleaned.split()) > len(page["cleaned_text"].split())):
            page["original_text"] = texts[page_number]
            page["cleaned_text"] = cleaned
            page["extraction_method"] = "ocr"
            report["pages"].append(page_number)
        else:
            report["failed_pages"].append(page_number)
    report["status"] = "done" if report["pages"] else "no_text_found"
    return report
