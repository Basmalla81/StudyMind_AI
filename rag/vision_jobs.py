"""Background vision jobs (VISION_MODE=background, the default)."""

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import get_settings
from .vision import DescriptionCache, VisionService, describe_figures

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-job")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()

PUBLIC_FIELDS = ("job_id", "lecture_id", "status", "total", "done", "described", "cached",
                 "failed", "skipped", "deferred", "chunks_indexed", "retry_after_seconds",
                 "queued_at", "started_at", "finished_at", "error")


def _status_path(settings, lecture_id: str) -> Path:
    return Path(settings.assets_dir) / lecture_id / "vision_job.json"


def _public(job: dict) -> dict:
    return {k: job.get(k) for k in PUBLIC_FIELDS}


def _save(job: dict, settings) -> None:
    try:
        path = _status_path(settings, job["lecture_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_public(job)), encoding="utf-8")
    except OSError as error:
        logger.warning("Could not save vision job status: %r", error)


def _is_current(job: dict) -> bool:
    with _lock:
        return _jobs.get(job["lecture_id"]) is job and not job.get("superseded")


def _run(job: dict, figures: list[dict], settings, store, vision, cache) -> None:
    # Imported here: step_multimodal imports rag.*, not the other way round.
    from step_multimodal import figure_to_chunks

    lecture_id = job["lecture_id"]
    if not _is_current(job):
        return
    job.update(status="running", started_at=time.time())
    _save(job, settings)

    def progress(report):
        job.update(done=report["described"] + report["cached"] + report["failed"] + report["skipped"]
                   + report.get("deferred", 0),
                   described=report["described"], cached=report["cached"],
                   failed=report["failed"], skipped=report["skipped"],
                   deferred=report.get("deferred", 0))

    try:
        report = describe_figures(figures, vision, cache, on_progress=progress)
        progress(report)
        chunks = [c for f in figures for c in figure_to_chunks(f, lecture_id)]
        if not _is_current(job) or not store.has_lecture(lecture_id):
            job.update(status="superseded", finished_at=time.time())
            logger.info("Vision job for %s superseded; %d chunks not written", lecture_id, len(chunks))
            return
        # Keep the description chunks already indexed (from the cache or an earlier
        # job, e.g. one stopped by the quota); a figure described again replaces its chunk.
        merged = {c["chunk_id"]: c for c in store.get_chunks(lecture_id, "image_description")}
        merged.update((c["chunk_id"], c) for c in chunks)
        written = store.add_chunks(lecture_id, list(merged.values()), "image_description")
        if report.get("quota_exhausted"):
            job.update(status="quota_exhausted", error=report["reason"],
                       retry_after_seconds=report.get("retry_after_seconds"))
        else:
            job.update(status="done")
        job.update(chunks_indexed=written, finished_at=time.time())
        logger.info("Vision job for %s: %s, %d figure chunks indexed", lecture_id, report, written)
    except Exception as error:
        logger.exception("Vision job for %s failed", lecture_id)
        job.update(status="failed", error=repr(error)[:300], finished_at=time.time())
    finally:
        _save(job, settings)


def schedule(lecture_id: str, figures: list[dict], *, settings=None, store=None,
             vision: VisionService | None = None, cache: DescriptionCache | None = None,
             wait: bool = False) -> dict:
    """Queue the description of `figures` for an indexed lecture."""
    settings = settings or get_settings()
    if store is None:
        from .vector_store import get_vector_store
        store = get_vector_store()
    vision = vision or VisionService(settings)
    cache = cache or DescriptionCache(f"{settings.assets_dir}/_vision_cache")

    job = {"job_id": uuid.uuid4().hex, "lecture_id": lecture_id, "status": "queued",
           "total": len(figures), "done": 0, "described": 0, "cached": 0, "failed": 0,
           "skipped": 0, "deferred": 0, "chunks_indexed": 0, "retry_after_seconds": None,
           "queued_at": time.time(),
           "started_at": None, "finished_at": None, "error": None}
    with _lock:
        previous = _jobs.get(lecture_id)
        if previous:
            previous["superseded"] = True
        _jobs[lecture_id] = job

    if not figures:
        job.update(status="done", finished_at=time.time())
        _save(job, settings)
        return _public(job)

    _save(job, settings)
    if wait:
        _run(job, figures, settings, store, vision, cache)
    else:
        _executor.submit(_run, job, figures, settings, store, vision, cache)
    return _public(job)


def cancel(lecture_id: str) -> None:
    """Called when a lecture is deleted: its running job will not write anything."""
    with _lock:
        job = _jobs.pop(lecture_id, None)
        if job:
            job["superseded"] = True


def status(lecture_id: str, settings=None) -> dict:
    """Current job status, from memory or from the saved file."""
    with _lock:
        job = _jobs.get(lecture_id)
    if job:
        return _public(job)
    settings = settings or get_settings()
    path = _status_path(settings, lecture_id)
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if saved.get("status") in ("queued", "running"):
            # The process that ran it is gone (server restart).
            saved["status"] = "interrupted"
        return saved
    return {"lecture_id": lecture_id, "status": "none"}
