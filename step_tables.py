"""Find tables with PyMuPDF and turn them into Markdown chunks."""

import logging
from contextlib import contextmanager

import pymupdf

from step2_clean import clean_text
from step3_language import detect_language

logger = logging.getLogger(__name__)

EXTRACTION_METHOD = "pymupdf_find_tables"
CAPTION_BAND = 36          # points above the table searched for a title line
MAX_CAPTION_WORDS = 30



def _cell(value) -> str:
    """One cell as a single clean line. Empty / merged cells stay empty (never invented)."""
    if value is None:
        return ""
    text = " ".join(clean_text(str(value)).split())
    return text.replace("|", "\\|")      # a "|" inside a cell would break the Markdown row


def _looks_like_header(row: list[str]) -> bool:
    """Every cell filled and none of them a plain number."""
    return bool(row) and all(row) and not any(c.replace(".", "", 1).isdigit() for c in row)


def lines_in_band(page, top: float, bottom: float) -> list[str]:
    """Whole text lines whose vertical centre lies between top and bottom."""
    lines: dict[tuple, list] = {}
    for x0, y0, x1, y1, word, block, line, _ in page.get_text("words"):
        if top <= (y0 + y1) / 2 <= bottom:
            lines.setdefault((block, line), []).append(word)
    return [clean_text(" ".join(words)).strip() for words in lines.values() if words]


def _caption_above(page, bbox) -> str:
    """The last line of text just above the table (e.g. "Table 2: ..."), if any."""
    lines = [line for line in lines_in_band(page, bbox[1] - CAPTION_BAND, bbox[1]) if line]
    if not lines:
        return ""
    return " ".join(lines[-1].split()[:MAX_CAPTION_WORDS])


@contextmanager
def _layout_model(enabled: bool):
    """Turn PyMuPDF's optional layout model on or off (it is slow on CPU)."""
    previous = getattr(pymupdf, "_layout_enabled", None)
    if previous is not None:
        pymupdf._layout_enabled = enabled
    try:
        yield
    finally:
        if previous is not None:
            pymupdf._layout_enabled = previous


# ---------- Quality gates (measured on 5 real lectures, see REAL_WORLD_PDF_VALIDATION_REPORT.md) ----------

MIN_TEXT_FILL = 0.7          # share of non-empty cells in a borderless table
MAX_TEXT_SPLITS = 0.15       # share of neighbouring cells that may look like one word cut in two
MAX_TEXT_CELL_WORDS = 6      # borderless tables have short cells; prose does not
MAX_TEXT_COLS = 10
MIN_TEXT_FULL_ROWS = 2       # data rows with every cell filled (scattered diagram labels have fewer)


def _fill(header: list[str], rows: list[list[str]]) -> float:
    cells = header + [c for row in rows for c in row]
    return sum(1 for c in cells if c) / max(len(cells), 1)


def _word_splits(rows: list[list[str]]) -> float:
    """How often a cell ends inside a word that continues in the next cell ("Pe | rc | ept")."""
    pairs = splits = 0
    for row in rows:
        for left, right in zip(row, row[1:]):
            if left and right:
                pairs += 1
                splits += left[-1].isalpha() and right[0].isalpha() and right[0].islower()
    return splits / pairs if pairs else 0.0


def plausible_text_table(header: list[str], rows: list[list[str]]) -> bool:
    """Accept a borderless table only if it really looks like a grid (raw detection has many false positives)."""
    all_rows = [header] + rows
    filled = [c for row in all_rows for c in row if c]
    if len(rows) < 2 or not 2 <= len(header) <= MAX_TEXT_COLS or not filled:
        return False
    # A bullet inside a cell means a bullet list was cut into columns.
    if any(mark in cell for cell in filled for mark in ("•", "▪", "◦", "●")):
        return False
    # Diagram labels scattered over a grid (ANN p. 9: a network with nodes A-E)
    # fill cells here and there; a real table has at least 2 complete data rows.
    if sum(all(row) for row in rows) < MIN_TEXT_FULL_ROWS:
        return False
    return (_fill(header, rows) >= MIN_TEXT_FILL
            and _word_splits(all_rows) <= MAX_TEXT_SPLITS
            and sum(len(c.split()) for c in filled) / len(filled) <= MAX_TEXT_CELL_WORDS)


def plausible_ruled_table(header: list[str], rows: list[list[str]]) -> bool:
    """Drop mostly-empty ruled grids without a full header (e.g. tree diagrams)."""
    return all(header) or _fill(header, rows) >= 0.4


def _find(page, page_number: int, strategy: str, use_layout_model: bool) -> list[dict]:
    try:
        with _layout_model(use_layout_model):
            found = page.find_tables(strategy=strategy)
            # the header is computed lazily; read it while the switch is still set
            headers = [table.header for table in found.tables]
    except Exception as error:                 # a broken page must not stop the lecture
        logger.warning("Table detection failed on page %d: %r", page_number, error)
        return []

    tables = []
    for table, found_header in zip(found.tables, headers):
        rows = [[_cell(c) for c in row] for row in table.extract()]
        caption = _caption_above(page, table.bbox)

        if strategy == "text":
            # Borderless detection often takes the title line as the first row:
            # a leading row with a single filled cell is a caption, not a header.
            while rows and sum(1 for c in rows[0] if c) <= 1:
                title = " ".join(c for c in rows.pop(0) if c)
                caption = caption or title

        if found_header.external and strategy != "text" and not _looks_like_header(rows[0] if rows else []):
            # The header sits above the table body (not inside its cells).
            header = [_cell(name) for name in found_header.names]
        else:
            # PyMuPDF sometimes takes the title line above a ruled table as an
            # "external" header; a complete, non-numeric first row is the real one.
            header, rows = (rows[0], rows[1:]) if rows else ([], [])

        check = plausible_text_table if strategy == "text" else plausible_ruled_table
        if strategy != "text" and rows and not check(header, rows):
            continue                                       # judged on the full grid

        rows = [row for row in rows if any(row)]           # drop fully empty rows
        width = max([len(header)] + [len(row) for row in rows])

        # Not a real table: one column, or nothing in it.
        if width < 2 or not rows:
            continue

        # Pad short rows with EMPTY cells so columns stay aligned.
        header = header + [""] * (width - len(header))
        rows = [row + [""] * (width - len(row)) for row in rows]

        if strategy == "text" and not plausible_text_table(header, rows):
            continue

        tables.append({
            "table_id": "",
            "page_number": page_number,
            "header": header,
            "rows": rows,
            "caption": caption,
            "bbox": [round(v, 1) for v in table.bbox],
            "strategy": strategy,
        })
    return tables


def tables_on_page(page, page_number: int, strategy: str = "lines",
                   use_layout_model: bool = False) -> list[dict]:
    """Return the tables found on one page."""
    if strategy == "auto":
        tables = _find(page, page_number, "lines", use_layout_model)
        if not tables:
            tables = _find(page, page_number, "text", use_layout_model)
    else:
        tables = _find(page, page_number, strategy, use_layout_model)
    for index, table in enumerate(tables, start=1):
        table["table_id"] = f"p{page_number:03d}_t{index}"
    return tables


def extract_tables(pdf_path: str, strategy: str = "lines", use_layout_model: bool = False) -> list[dict]:
    """All tables of a PDF, in page order."""
    tables = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            tables.extend(tables_on_page(page, page_number, strategy, use_layout_model))
    return tables



def _row_line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table_to_chunks(table: dict, lecture_id: str, max_words: int = 180) -> list[dict]:
    """One chunk for a small table."""
    header_lines = [_row_line(table["header"]), _row_line(["---"] * len(table["header"]))]
    title = f"Table on page {table['page_number']}"
    if table["caption"]:
        title += f": {table['caption']}"

    # + 5 words for the "(rows a-b of n)" label added when the table is split.
    fixed_words = len(" ".join([title] + header_lines).split()) + 5
    groups, current, words = [], [], fixed_words
    for index, row in enumerate(table["rows"], start=1):
        row_words = len(_row_line(row).split())
        if current and words + row_words > max_words:
            groups.append(current)
            current, words = [], fixed_words
        current.append((index, row))
        words += row_words
    if current:
        groups.append(current)

    total = len(table["rows"])
    table_id = f"{lecture_id}_{table['table_id']}"
    chunks = []
    for part, group in enumerate(groups, start=1):
        start, end = group[0][0], group[-1][0]
        heading = title if len(groups) == 1 else f"{title} (rows {start}-{end} of {total})"
        text = "\n".join([heading, *header_lines, *(_row_line(row) for _, row in group)])
        chunks.append({
            "chunk_id": f"{table_id}_{part:02d}",
            "lecture_id": lecture_id,
            "page_number": table["page_number"],
            "language": detect_language(text),
            "text": text,
            "word_count": len(text.split()),
            "content_type": "table",
            "extraction_method": f"{EXTRACTION_METHOD}:{table.get('strategy', 'lines')}",
            "table_id": table_id,
            "row_start": start,
            "row_end": end,
            "row_count": total,
        })
    return chunks
