"""FastAPI router for the chatbot."""

import logging
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Path as PathParam

from processing import LectureProcessingError, process_lecture
import step_multimodal
from step_images import remove_lecture_assets

from .config import get_settings
from .embeddings import EmbeddingError
from .llm_service import LLMAuthError, LLMConfigError, LLMError, LLMTimeoutError
from .rag_pipeline import LectureNotIndexedError, get_pipeline
from .schemas import ChatRequest, ChatResponse, IndexResponse
from . import vision_jobs
from .vector_store import VectorStoreError, get_vector_store

logger = logging.getLogger(__name__)

# uuid4().hex ids from the upload endpoint, plus readable ids like "demo".
# Anything else (slashes, dots ...) is rejected, so ids are safe in file paths.
LECTURE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_LECTURE_ID_RE = re.compile(LECTURE_ID_PATTERN)

LectureId = PathParam(..., pattern=LECTURE_ID_PATTERN, description="Lecture id from POST /api/lectures")

router = APIRouter(prefix="/api/lectures", tags=["RAG chatbot"])


def is_valid_lecture_id(lecture_id: str) -> bool:
    return bool(_LECTURE_ID_RE.fullmatch(lecture_id))


def index_chunks(chunks: list[dict], lecture_title: str | None = None) -> int:
    """Helper for the upload endpoint: store a lecture's chunks."""
    return get_vector_store().index_lecture(chunks, lecture_title=lecture_title)


@router.post("/{lecture_id}/chat", response_model=ChatResponse)
def chat(body: ChatRequest, lecture_id: str = LectureId) -> ChatResponse:
    try:
        return get_pipeline().answer(
            lecture_id,
            body.question,
            language=body.language,
            history=[turn.model_dump() for turn in body.history],
        )
    except LectureNotIndexedError:
        raise HTTPException(404, "Lecture not found or not indexed yet. Upload it first "
                                 "or call POST /api/lectures/{id}/index.")
    except ValueError as error:
        raise HTTPException(422, str(error))
    except LLMTimeoutError as error:
        raise HTTPException(504, str(error))
    except (LLMConfigError, LLMAuthError) as error:
        logger.error("LLM configuration problem: %s", error)
        raise HTTPException(503, "The chatbot is not available right now (LLM configuration).")
    except LLMError as error:
        raise HTTPException(502, str(error))
    except (EmbeddingError, VectorStoreError) as error:
        logger.exception("Retrieval failed")
        raise HTTPException(503, "The search service is not available right now.") from error


@router.post("/{lecture_id}/index", response_model=IndexResponse)
def reindex(lecture_id: str = LectureId) -> IndexResponse:
    pdf_path = Path(get_settings().upload_dir) / f"{lecture_id}.pdf"
    if not pdf_path.is_file():
        raise HTTPException(404, "No uploaded PDF with this lecture id.")

    try:
        result = process_lecture(str(pdf_path), lecture_id)
        count = index_chunks(result["chunks"])
        pending = step_multimodal.take_pending_figures(result.get("multimodal", {}))
        if pending:
            vision_jobs.schedule(lecture_id, pending, settings=step_multimodal.current_settings())
    except LectureProcessingError as error:
        raise HTTPException(422, str(error))
    except ValueError as error:
        raise HTTPException(422, str(error))
    except (EmbeddingError, VectorStoreError) as error:
        logger.exception("Indexing failed")
        raise HTTPException(503, "Could not index the lecture right now.") from error

    return IndexResponse(lecture_id=lecture_id, indexed=True, chunks=count)


@router.delete("/{lecture_id}/index", response_model=IndexResponse)
def delete_index(lecture_id: str = LectureId) -> IndexResponse:
    try:
        removed = get_vector_store().delete_lecture(lecture_id)
    except (EmbeddingError, VectorStoreError) as error:
        logger.exception("Delete failed")
        raise HTTPException(503, "Could not reach the vector database.") from error
    # A running vision job must not write into the deleted lecture.
    vision_jobs.cancel(lecture_id)
    # Extracted figures of this lecture (lecture_assets/<id>/); the id is validated above.
    remove_lecture_assets(get_settings().assets_dir, lecture_id)
    if not removed:
        raise HTTPException(404, "This lecture has no index.")
    return IndexResponse(lecture_id=lecture_id, indexed=False, chunks=removed)


@router.get("/{lecture_id}/vision")
def vision_status(lecture_id: str = LectureId) -> dict:
    """Status and counts of the lecture's background vision job."""
    return vision_jobs.status(lecture_id, settings=step_multimodal.current_settings())
