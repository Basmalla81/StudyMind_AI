"""All RAG settings in one place, read from environment variables (.env)."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains the rag/ package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _path(name: str, default: str) -> str:
    """Relative paths in .env are relative to the project root, not the cwd."""
    path = Path(os.getenv(name, default))
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


@dataclass(frozen=True)
class Settings:
    # ---------- Embeddings ----------
    embedding_model: str = "intfloat/multilingual-e5-base"

    # ---------- Vector database (ChromaDB) ----------
    chroma_dir: str = str(PROJECT_ROOT / "chroma_db")
    collection_name: str = "lecture_chunks"

    # ---------- Retrieval ----------
    top_k: int = 5
    max_distance: float = 0.215
    relative_margin: float = 0.03
    max_context_chars: int = 12000

    # ---------- LLM (any OpenAI-compatible /chat/completions API) ----------
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    # Groq retired llama-3.3-70b-versatile; gpt-oss-120b is a reasoning model whose
    # hidden reasoning counts toward max_tokens, hence 1500.
    llm_model: str = "openai/gpt-oss-120b"
    llm_timeout: float = 30.0
    llm_max_tokens: int = 1500
    llm_temperature: float = 0.1

    # ---------- Files ----------
    upload_dir: str = str(PROJECT_ROOT / "uploads")

    # ---------- PDF tables / images / OCR (see PDF_MULTIMODAL_IMPLEMENTATION.md) ----------
    tables_enabled: bool = True
    # "auto" = ruled tables, plus a filtered borderless fallback on pages without one
    # (step_tables.tables_on_page); "lines" = ruled only; "text" = filtered borderless only.
    table_strategy: str = "auto"
    table_max_words: int = 180           # one table chunk stays well under the 512-token e5 limit
    table_layout_model: bool = False     # pymupdf-layout ONNX model in find_tables (slow, see step_tables)
    images_enabled: bool = True          # extract embedded images + vector diagrams to assets_dir
    image_min_side: int = 80             # px; smaller images are icons/bullets
    image_max_per_lecture: int = 40
    image_max_side: int = 1600           # px; larger images are downscaled before vision
    image_repeat_skip: int = 3           # an image on this many pages or more is a logo
    assets_dir: str = str(PROJECT_ROOT / "lecture_assets")

    # Vision model: SEPARATE from the text LLM (the text model may not accept images).
    vision_enabled: bool = False
    vision_base_url: str = "https://api.groq.com/openai/v1"
    vision_api_key: str = ""
    # Verified 2026-11-30: accepts image_url input on Groq (gpt-oss-120b returns 400).
    vision_model: str = "qwen/qwen3.8-27b"
    vision_timeout: float = 60.0
    vision_max_tokens: int = 1600   # 900 cut off a dense Arabic slide (Groq 400 json_validate_failed)
    vision_max_retries: int = 4         # 429 / 5xx retries, waiting Retry-After (max 30 s each)
    vision_mode: str = "background"

    # OCR (Tesseract through PyMuPDF), only for pages without enough native text.
    ocr_enabled: bool = False
    ocr_languages: str = "ara+eng"
    ocr_min_chars: int = 30
    ocr_dpi: int = 300
    tessdata_dir: str = ""
    ocr_engine: str = "auto"            # auto | cli (tesseract.exe) | pymupdf (see step_ocr.py)
    tesseract_cmd: str = ""             # empty = PATH or C:\Program Files\Tesseract-OCR
    ocr_min_conf: float = 60.0          # cli engine: words below this confidence are dropped
    ocr_min_words: int = 5              # OCR text with fewer real words is treated as noise


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@lru_cache
def get_settings() -> Settings:
    """Read the environment once and cache the result."""

    defaults = Settings()
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
        chroma_dir=_path("CHROMA_DIR", defaults.chroma_dir),
        collection_name=os.getenv("COLLECTION_NAME", defaults.collection_name),
        top_k=_int("RAG_TOP_K", defaults.top_k),
        max_distance=_float("RAG_MAX_DISTANCE", defaults.max_distance),
        relative_margin=_float("RAG_RELATIVE_MARGIN", defaults.relative_margin),
        max_context_chars=_int("MAX_CONTEXT_CHARS", defaults.max_context_chars),
        llm_base_url=os.getenv("LLM_BASE_URL", defaults.llm_base_url).rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", defaults.llm_model),
        llm_timeout=_float("LLM_TIMEOUT", defaults.llm_timeout),
        llm_max_tokens=_int("LLM_MAX_TOKENS", defaults.llm_max_tokens),
        llm_temperature=_float("LLM_TEMPERATURE", defaults.llm_temperature),
        upload_dir=_path("UPLOAD_DIR", defaults.upload_dir),
        tables_enabled=_bool("TABLES_ENABLED", defaults.tables_enabled),
        table_strategy=os.getenv("TABLE_STRATEGY", defaults.table_strategy),
        table_max_words=_int("TABLE_MAX_WORDS", defaults.table_max_words),
        table_layout_model=_bool("TABLE_LAYOUT_MODEL", defaults.table_layout_model),
        images_enabled=_bool("IMAGES_ENABLED", defaults.images_enabled),
        image_min_side=_int("IMAGE_MIN_SIDE", defaults.image_min_side),
        image_max_per_lecture=_int("IMAGE_MAX_PER_LECTURE", defaults.image_max_per_lecture),
        image_max_side=_int("IMAGE_MAX_SIDE", defaults.image_max_side),
        image_repeat_skip=_int("IMAGE_REPEAT_SKIP", defaults.image_repeat_skip),
        assets_dir=_path("ASSETS_DIR", defaults.assets_dir),
        vision_enabled=_bool("VISION_ENABLED", defaults.vision_enabled),
        vision_base_url=os.getenv("VISION_BASE_URL", defaults.vision_base_url).rstrip("/"),
        vision_api_key=os.getenv("VISION_API_KEY", ""),
        vision_model=os.getenv("VISION_MODEL", defaults.vision_model),
        vision_timeout=_float("VISION_TIMEOUT", defaults.vision_timeout),
        vision_max_tokens=_int("VISION_MAX_TOKENS", defaults.vision_max_tokens),
        vision_max_retries=_int("VISION_MAX_RETRIES", defaults.vision_max_retries),
        vision_mode=os.getenv("VISION_MODE", defaults.vision_mode),
        ocr_enabled=_bool("OCR_ENABLED", defaults.ocr_enabled),
        ocr_languages=os.getenv("OCR_LANGUAGES", defaults.ocr_languages),
        ocr_min_chars=_int("OCR_MIN_CHARS", defaults.ocr_min_chars),
        ocr_dpi=_int("OCR_DPI", defaults.ocr_dpi),
        tessdata_dir=_path("TESSDATA_DIR", "") if os.getenv("TESSDATA_DIR") else "",
        ocr_engine=os.getenv("OCR_ENGINE", defaults.ocr_engine),
        tesseract_cmd=os.getenv("TESSERACT_CMD", ""),
        ocr_min_conf=_float("OCR_MIN_CONF", defaults.ocr_min_conf),
        ocr_min_words=_int("OCR_MIN_WORDS", defaults.ocr_min_words),
    )
