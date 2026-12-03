"""Images: extract the figures of a lecture PDF and save them as PNG assets."""

import hashlib
import logging
import re
import shutil
from pathlib import Path

import pymupdf

from step_tables import lines_in_band

logger = logging.getLogger(__name__)

SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
FULL_PAGE = 0.8          # an image covering more than this share of the page is a scanned page (skipped)
MIN_VECTOR_SIDE = 72     # points (1 inch); smaller drawing clusters are underlines / icons
MIN_VECTOR_PATHS = 4     # a diagram has several shapes; a frame or a single line does not count
VECTOR_DPI = 150
CAPTION_BAND = 50
MAX_CAPTION_WORDS = 40


def lecture_asset_dir(assets_dir: str, lecture_id: str) -> Path:
    """assets_dir/<lecture_id>; lecture ids with path characters are refused."""
    if not SAFE_ID.fullmatch(lecture_id):
        raise ValueError("Invalid lecture id for an asset path.")
    return Path(assets_dir) / lecture_id


def remove_lecture_assets(assets_dir: str, lecture_id: str) -> bool:
    folder = lecture_asset_dir(assets_dir, lecture_id)
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
        return True
    return False


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    """Share of a's area that lies inside b."""
    inter = pymupdf.Rect(a) & b
    return 0.0 if inter.is_empty or a.is_empty else inter.get_area() / a.get_area()


def _caption_near(page, rect: pymupdf.Rect) -> str:
    """Text just below (or else just above) a figure, e.g. "Figure 3: ...". Real PDF text only."""
    for top, bottom in ((rect.y1, rect.y1 + CAPTION_BAND), (rect.y0 - CAPTION_BAND, rect.y0)):
        text = " ".join(" ".join(lines_in_band(page, top, bottom)).split())
        if text:
            return " ".join(text.split()[:MAX_CAPTION_WORDS])
    return ""


def _rgb(pix: pymupdf.Pixmap) -> pymupdf.Pixmap:
    """CMYK / gray+alpha / indexed -> plain RGB, so every asset is an ordinary PNG."""
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)                   # drop alpha
    if pix.colorspace is None or pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return pix


def _limit_size(pix: pymupdf.Pixmap, max_side: int) -> pymupdf.Pixmap:
    while max(pix.width, pix.height) > max_side:
        pix.shrink(1)                                  # halves both sides
    return pix


def _hash(pix: pymupdf.Pixmap) -> str:
    """Hash of the pixels: the same picture -> the same id, on every page and every run."""
    digest = hashlib.sha256(f"{pix.width}x{pix.height}x{pix.n}".encode())
    digest.update(pix.samples)
    return digest.hexdigest()


def _embedded_figures(document, page, page_number, min_side, report) -> list[dict]:
    figures = []
    page_area = page.rect.get_area()
    for info in page.get_images(full=True):
        xref, smask = info[0], info[1]
        if min(info[2], info[3]) < min_side:
            report["skipped_small"] += 1               # declared size: no need to decode it
            continue
        rects = page.get_image_rects(xref)
        if not rects:
            continue                                   # in the PDF but not shown on this page
        rect = rects[0]
        if rect.get_area() / page_area > FULL_PAGE:
            report["skipped_full_page"] += 1           # a scanned page: not supported
            continue
        try:
            pix = pymupdf.Pixmap(document, xref)
            if smask:
                try:
                    pix = pymupdf.Pixmap(pix, pymupdf.Pixmap(document, smask))
                except Exception:
                    pass                               # mask does not fit: keep the picture itself
            pix = _rgb(pix)
        except Exception as error:
            logger.warning("Could not decode image xref %d on page %d: %r", xref, page_number, error)
            report["failed"] += 1
            continue
        if min(pix.width, pix.height) < min_side:
            report["skipped_small"] += 1
            continue
        figures.append({"pix": pix, "rect": rect, "source": "embedded"})
    return figures


def _vector_figures(page, page_number, avoid: list, report) -> list[dict]:
    figures = []
    try:
        drawings = page.get_drawings()
        clusters = page.cluster_drawings(drawings=drawings)
    except Exception as error:
        logger.warning("Could not read drawings on page %d: %r", page_number, error)
        return figures

    page_area = page.rect.get_area()
    for rect in clusters:
        rect = pymupdf.Rect(rect)
        if rect.width < MIN_VECTOR_SIDE or rect.height < MIN_VECTOR_SIDE:
            continue
        if rect.get_area() / page_area > 0.95:
            continue                                   # page border / background
        if any(_overlap(rect, pymupdf.Rect(box)) > 0.5 for box in avoid):
            continue                                   # a table grid: already a table chunk
        paths = sum(1 for d in drawings if pymupdf.Rect(d["rect"]).intersects(rect))
        if paths < MIN_VECTOR_PATHS:
            continue
        clip = (rect + (-6, -6, 6, 6)) & page.rect     # small margin so edge labels are kept
        figures.append({"pix": page.get_pixmap(clip=clip, dpi=VECTOR_DPI), "rect": rect,
                        "source": "vector"})
    report["vector_figures"] += len(figures)
    return figures


def extract_images(
    pdf_path: str,
    lecture_id: str,
    assets_dir: str,
    *,
    min_side: int = 80,
    max_images: int = 40,
    max_side: int = 1600,
    repeat_skip: int = 3,
    table_boxes: dict[int, list] | None = None,
) -> tuple[list[dict], dict]:
    """Save the lecture's figures as assets_dir/<lecture_id>/<image_id>.png."""
    report = {"found": 0, "saved": 0, "skipped_small": 0, "skipped_repeated": 0,
              "skipped_full_page": 0, "skipped_limit": 0, "vector_figures": 0, "failed": 0}
    table_boxes = table_boxes or {}
    folder = lecture_asset_dir(assets_dir, lecture_id)
    remove_lecture_assets(assets_dir, lecture_id)

    candidates = []                                    # (page_number, figure, hash)
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            figures = _embedded_figures(document, page, page_number, min_side, report)
            figures += _vector_figures(page, page_number, table_boxes.get(page_number, []), report)
            for figure in figures:
                figure["pix"] = _limit_size(figure["pix"], max_side)
                figure["caption"] = _caption_near(page, figure["rect"])
                candidates.append((page_number, figure, _hash(figure["pix"])))

    report["found"] = len(candidates)

    # A picture repeated on many pages is a logo / background, not content.
    pages_by_hash: dict[str, set] = {}
    for page_number, _, digest in candidates:
        pages_by_hash.setdefault(digest, set()).add(page_number)

    results, seen = [], set()
    for page_number, figure, digest in candidates:
        if len(pages_by_hash[digest]) >= repeat_skip:
            report["skipped_repeated"] += 1
            continue
        if (digest, page_number) in seen:
            continue                                   # same picture twice on one page
        if len(results) >= max_images:
            report["skipped_limit"] += 1
            continue
        seen.add((digest, page_number))

        image_id = f"img_{digest[:16]}"
        path = folder / f"{image_id}.png"
        if not path.exists():                          # same picture on 2 pages: one file
            folder.mkdir(parents=True, exist_ok=True)
            figure["pix"].save(str(path))
        results.append({
            "image_id": image_id,
            "page_number": page_number,
            "asset_path": path.as_posix(),
            "sha256": digest,
            "width": figure["pix"].width,
            "height": figure["pix"].height,
            "source": figure["source"],
            "caption": figure["caption"],
        })

    report["saved"] = len(results)
    return results, report
