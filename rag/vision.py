"""Optional vision model: describe lecture figures as searchable text."""

import base64
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import httpx

from .config import get_settings
from .llm_service import RETRY_STATUS

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1"
MAX_VISION_RETRY_WAIT = 30.0


# A 429 that asks for a longer wait than this, or names a DAILY limit, means the
# provider quota is used up: retrying every 30 s only wastes minutes per figure.
QUOTA_PATTERN = re.compile(r"per day|\bTPD\b|\bRPD\b|daily", re.I)
# Groq writes waits as "7m35.3s", "1h2m3s" or "330ms" (milliseconds: not 330 minutes).
TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", re.I)


def _retry_after(response: httpx.Response) -> float:
    try:
        return max(float(response.headers.get("retry-after", 5)), 0.5)
    except ValueError:
        return 5.0


def _quota_wait(response: httpx.Response) -> float | None:
    """Seconds until the quota resets if this 429 is a used-up quota, else None."""
    if response.status_code != 429:
        return None
    wait = _retry_after(response) if "retry-after" in response.headers else 0.0
    match = TRY_AGAIN.search(response.text or "")
    if match and any(match.groups()):
        h, m, sec = (float(g) if g else 0.0 for g in match.groups()[:3])
        if match.group(4) and match.group(4).lower() == "ms":
            sec /= 1000
        wait = max(wait, h * 3600 + m * 60 + sec)
    if wait > MAX_VISION_RETRY_WAIT or QUOTA_PATTERN.search(response.text or ""):
        return wait
    return None


KINDS = {"diagram", "chart", "table", "screenshot", "photo", "equation", "decorative", "other"}

VISION_PROMPT = """You describe ONE image taken from a university lecture PDF, so that students can find it by searching.

Describe ONLY what is visible in the image.
- Do not guess text or numbers you cannot read clearly; write "unreadable" instead.
- Do not add outside knowledge, explanations or conclusions that are not shown.
- Keep labels and text in their original language (Arabic stays Arabic, English stays English).

Include, when present:
- what kind of image it is;
- every readable label, title and short text;
- the components and how arrows or lines connect them, written as "A -> B (label)";
- for charts: title, axes and units, legend, each series, readable values, and the visible trend;
- for tables: the headers and the rows.

If the image is only decorative (logo, background, portrait, icon) with no lecture content, use kind "decorative".

Reply with a single JSON object and nothing else:
{"kind": "diagram|chart|table|screenshot|photo|equation|decorative|other", "description": "<factual description>", "visible_text": "<readable text in the image, or empty>"}"""


class VisionError(RuntimeError):
    """Base class: the figure stays without a description."""


class VisionUnavailableError(VisionError):
    """Vision is disabled or not configured (no key / model)."""


class VisionUnsupportedError(VisionError):
    """The configured model rejected image input."""


class VisionTimeoutError(VisionError):
    pass


class VisionUpstreamError(VisionError):
    pass


class VisionQuotaError(VisionError):
    """The provider's quota is used up (e.g. Groq tokens-per-day): stop for now."""

    def __init__(self, message: str, retry_after: float = 0.0):
        super().__init__(message)
        self.retry_after = retry_after


def _parse(content: str) -> dict:
    """Read the model's JSON (tolerates <think> blocks and ``` fences)."""
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in the vision output.")
    data = json.loads(text[start:end + 1])
    description = " ".join(str(data.get("description", "")).split())
    if not description:
        raise ValueError("Empty description.")
    kind = str(data.get("kind", "other")).strip().lower()
    return {
        "kind": kind if kind in KINDS else "other",
        "description": description,
        "visible_text": " ".join(str(data.get("visible_text", "") or "").split()),
    }


class VisionService:
    def __init__(self, settings=None, http_client: httpx.Client | None = None):
        self.settings = settings or get_settings()
        self._client = http_client
        self.unsupported = False          # set after the model refuses images once

    @property
    def model(self) -> str:
        return self.settings.vision_model

    def available(self) -> bool:
        s = self.settings
        return bool(s.vision_enabled and s.vision_api_key and s.vision_model
                    and s.vision_base_url and not self.unsupported)

    def unavailable_reason(self) -> str:
        s = self.settings
        if not s.vision_enabled:
            return "vision disabled (VISION_ENABLED=false)"
        if not s.vision_api_key:
            return "VISION_API_KEY is not set"
        if self.unsupported:
            return f"model {s.vision_model} does not accept images"
        return "vision not configured"

    def describe(self, png: bytes) -> dict:
        if not self.available():
            raise VisionUnavailableError(self.unavailable_reason())
        s = self.settings
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        payload = {
            "model": s.vision_model,
            "temperature": 0.0,
            "max_tokens": s.vision_max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": VISION_PROMPT},
                {"type": "image_url", "image_url": {"url": url}},
            ]}],
        }
        headers = {"Authorization": f"Bearer {s.vision_api_key}"}
        client = self._client or httpx.Client(timeout=s.vision_timeout)
        try:
            response = None
            attempts = 1 + max(0, s.vision_max_retries)
            for attempt in range(1, attempts + 1):
                try:
                    response = client.post(f"{s.vision_base_url}/chat/completions",
                                           json=payload, headers=headers)
                except httpx.TimeoutException as error:
                    raise VisionTimeoutError("The vision model took too long.") from error
                except httpx.HTTPError as error:
                    raise VisionUpstreamError("Could not reach the vision service.") from error
                quota_wait = _quota_wait(response)
                if quota_wait is not None:
                    logger.warning("Vision quota reached (%s): %s", response.status_code,
                                   response.text[:200])
                    minutes = max(1, round(quota_wait / 60)) if quota_wait else None
                    raise VisionQuotaError(
                        "The vision provider's quota is used up"
                        + (f"; try again in about {minutes} min." if minutes else "."),
                        retry_after=quota_wait)
                if response.status_code in RETRY_STATUS and attempt < attempts:
                    time.sleep(min(_retry_after(response), MAX_VISION_RETRY_WAIT))
                    continue
                break
        finally:
            if self._client is None:
                client.close()

        if response.status_code in (401, 403):
            raise VisionUnavailableError("The vision service rejected VISION_API_KEY.")
        if response.status_code == 400 and re.search(r"image|content must be a string|multimodal",
                                                      response.text, re.I):
            self.unsupported = True                    # stop sending images to this model
            raise VisionUnsupportedError(f"Model {s.vision_model} does not accept images.")
        if response.status_code != 200:
            logger.error("Vision error %s: %s", response.status_code, response.text[:300])
            raise VisionUpstreamError(f"The vision service returned an error ({response.status_code}).")
        try:
            return _parse(response.json()["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise VisionUpstreamError("The vision model returned an unreadable answer.") from error


class DescriptionCache:
    """One small JSON file per (image hash, model, prompt version)."""

    def __init__(self, folder: str):
        self.folder = Path(folder)

    def _path(self, image_sha: str, model: str) -> Path:
        key = hashlib.sha256(f"{image_sha}|{model}|{PROMPT_VERSION}".encode()).hexdigest()
        return self.folder / f"{key}.json"

    def get(self, image_sha: str, model: str) -> dict | None:
        path = self._path(image_sha, model)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, image_sha: str, model: str, result: dict) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._path(image_sha, model).write_text(
                json.dumps({**result, "model": model, "prompt_version": PROMPT_VERSION},
                           ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            logger.warning("Could not write the vision cache: %r", error)


def describe_figures(figures: list[dict], service: VisionService, cache: DescriptionCache,
                     cache_only: bool = False, on_progress=None) -> dict:
    """Describe each figure (or take it from the cache) and store the result in figure["analysis"]."""
    report = {"described": 0, "cached": 0, "pending": 0, "deferred": 0, "skipped": 0, "failed": 0,
              "reason": None, "quota_exhausted": False, "retry_after_seconds": None}
    for figure in figures:
        if on_progress:
            on_progress(report)
        cached = cache.get(figure["sha256"], service.model)
        if cached:
            figure["analysis"] = {"status": "cached", **cached}
            report["cached"] += 1
            continue
        if report["quota_exhausted"]:
            figure["analysis"] = {"status": "deferred", "reason": report["reason"]}
            report["deferred"] += 1
            continue
        if cache_only and service.available():
            figure["analysis"] = {"status": "pending"}
            report["pending"] += 1
            continue
        if not service.available():
            figure["analysis"] = {"status": "skipped", "reason": service.unavailable_reason()}
            report["skipped"] += 1
            report["reason"] = service.unavailable_reason()
            continue
        try:
            result = service.describe(Path(figure["asset_path"]).read_bytes())
        except VisionQuotaError as error:
            logger.warning("Vision quota used up at %s (page %d): deferring the remaining figures",
                           figure["image_id"], figure["page_number"])
            figure["analysis"] = {"status": "deferred", "reason": str(error)}
            report.update(quota_exhausted=True, reason=str(error),
                          retry_after_seconds=round(error.retry_after) or None)
            report["deferred"] += 1
            continue
        except (VisionError, OSError) as error:
            logger.warning("Vision failed for %s (page %d): %s",
                           figure["image_id"], figure["page_number"], error)
            figure["analysis"] = {"status": "failed", "reason": str(error)}
            report["failed"] += 1
            report["reason"] = str(error)
            continue
        cache.put(figure["sha256"], service.model, result)
        figure["analysis"] = {"status": "described", **result, "model": service.model}
        report["described"] += 1
    return report
