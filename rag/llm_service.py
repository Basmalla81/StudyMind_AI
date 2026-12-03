"""LLM client for any OpenAI-compatible /chat/completions API."""

import json
import logging
import time

import httpx

from .config import get_settings

logger = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 10.0   # seconds; never keep a student waiting longer than this


def _retry_delay(response: httpx.Response) -> float:
    """Use the provider's Retry-After header (Groq sends it on 429), capped."""
    try:
        wait = float(response.headers.get("retry-after", 1.5))
    except ValueError:
        wait = 1.5
    return min(max(wait, 0.5), MAX_RETRY_WAIT)


class LLMError(RuntimeError):
    """Base class. The message is safe to show to the user."""


class LLMConfigError(LLMError):
    """Missing API key / model / base URL."""


class LLMAuthError(LLMError):
    """The provider rejected the API key."""


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""


class LLMUpstreamError(LLMError):
    """Any other provider failure (rate limit, 5xx, bad output)."""


class LLMService:
    def __init__(self, settings=None, http_client: httpx.Client | None = None):
        self.settings = settings or get_settings()
        self._client = http_client

    def _check_config(self) -> None:
        if not self.settings.llm_api_key:
            raise LLMConfigError(
                "The chatbot is not configured: LLM_API_KEY is missing in .env."
            )
        if not self.settings.llm_model or not self.settings.llm_base_url:
            raise LLMConfigError("LLM_MODEL and LLM_BASE_URL must be set in .env.")

    def _post(self, payload: dict) -> httpx.Response:
        s = self.settings
        headers = {"Authorization": f"Bearer {s.llm_api_key}"}
        url = f"{s.llm_base_url}/chat/completions"
        client = self._client or httpx.Client(timeout=s.llm_timeout)

        try:
            for attempt in (1, 2):            # one retry for transient errors
                try:
                    response = client.post(url, json=payload, headers=headers)
                except httpx.TimeoutException as error:
                    raise LLMTimeoutError("The language model took too long to answer.") from error
                except httpx.HTTPError as error:
                    raise LLMUpstreamError("Could not reach the language model service.") from error

                if response.status_code in RETRY_STATUS and attempt == 1:
                    wait = _retry_delay(response)
                    logger.warning("LLM returned %s, retrying once in %.1fs", response.status_code, wait)
                    time.sleep(wait)
                    continue
                return response
        finally:
            if self._client is None:
                client.close()

    def generate(self, system_prompt: str, messages: list[dict]) -> dict:
        """Call the LLM and return its parsed JSON answer."""
        self._check_config()
        s = self.settings
        payload = {
            "model": s.llm_model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "temperature": s.llm_temperature,
            "max_tokens": s.llm_max_tokens,
            "response_format": {"type": "json_object"},
        }

        response = self._post(payload)

        if response.status_code in (401, 403):
            raise LLMAuthError("The language model rejected the API key (check LLM_API_KEY).")
        if response.status_code != 200:
            logger.error("LLM error %s: %s", response.status_code, response.text[:300])
            raise LLMUpstreamError(
                f"The language model service returned an error ({response.status_code})."
            )

        try:
            content = response.json()["choices"][0]["message"]["content"]
            return parse_llm_json(content)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMUpstreamError("The language model returned an unreadable answer.") from error


def parse_llm_json(content: str) -> dict:
    """Parse and normalize the model's JSON reply (tolerates ```json fences)."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in the model output.")
    data = json.loads(text[start:end + 1])

    answer = str(data.get("answer", "")).strip()
    cited = []
    for item in data.get("cited_sources") or []:
        # Accept 2, "2", "S2", "[S2]".
        digits = "".join(ch for ch in str(item) if ch.isdigit())
        if digits:
            cited.append(int(digits))

    return {
        "answer": answer,
        "cited_sources": cited,
        "insufficient_context": bool(data.get("insufficient_context", False)),
    }
