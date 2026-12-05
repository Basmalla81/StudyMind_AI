"""
Input : the "pages" list returned by processing.process_lecture()
        [{"page_number": 1, "language": "English", "text": "..."}, ...]
Output: one dict with the four parts from the project documentation:
        main topics, important points, key definitions, organized sections.

How it works (simple map-merge):
  1. Group the pages into sections of about SECTION_WORDS words.
  2. Ask the LLM to summarize each section (JSON answer).
  3. Merge the sections into one lecture summary.

Run from the project root (the folder that contains processing.py):
    python -m summarization_quiz.summarizer path/to/lecture.pdf --lang en
"""

import json
import logging
import time

from rag.llm_service import (
    LLMAuthError,
    LLMError,
    LLMService,
    LLMUpstreamError,
)

logger = logging.getLogger(__name__)

# ============================================================
# Settings
# ============================================================

RATE_LIMIT_RETRIES = 4      # how many times we wait and retry after a 429
RATE_LIMIT_MAX_WAIT = 60    # never wait more than this many seconds at once
BAD_REQUEST_RETRIES = 2     # a 400 is usually the model writing broken JSON: try again
RETRY_MAX_TOKENS = 4000     # on a retry, leave more room in case the answer was cut off

SECTION_WORDS = 500         # about this many words are sent to the LLM per call (slides have few words, so this is ~10-15 slides)
SECTION_MAX_TOKENS = 2500   # room for the JSON answer (the chat default is smaller)

LANGUAGE_NAMES = {"en": "English", "ar": "Arabic"}

SYSTEM_PROMPT = """You are a study assistant that summarizes university lecture material.

RULES
- Use ONLY the lecture text you are given. Do not add outside knowledge, examples or facts.
- Write every value in {language}. Keep technical terms, names, formulas and code in their original form.
- The text may contain markers like [Page 3]. Never copy the markers into your answer.
- The text can be noisy (broken words from slides). Do your best, and do not guess missing content.
- Include a definition only if the text actually defines the term.
- When you mention a term or name from the lecture, copy it exactly as written in the text. Do not retype words from memory.
- Main topics are subjects of the lecture (for example "Activation functions"), never single parameters, numbers or formulas.
- If the text is a worked example, say in one or two sentences what the example shows and its result. Do not list every number or step.

Return ONLY one JSON object with exactly these keys:
{
  "title": "short title of this part of the lecture",
  "summary": "2-4 sentences",
  "main_topics": ["up to 5 short topics"],
  "important_points": ["up to 6 key facts from the text"],
  "key_definitions": [{"term": "...", "definition": "..."}]
}
Use empty lists when the text has nothing for a key."""


# ============================================================
# 1. LLM client that returns the raw JSON (the chat client reshapes it)
# ============================================================

class SummaryLLM(LLMService):
    """Same client as the chatbot, but it keeps ALL the JSON keys."""

    def generate_json(self, system_prompt: str, user_message: str) -> dict:
        self._check_config()
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": self.settings.llm_temperature,
            "max_tokens": SECTION_MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        response = self._post_with_waits(payload)

        # 400 = most often the model produced broken JSON (or ran out of tokens).
        # Try again with more room; the last try also drops response_format.
        for attempt in range(BAD_REQUEST_RETRIES):
            if response.status_code != 400:
                break
            logger.warning("LLM returned 400, retrying (%d/%d): %s",
                           attempt + 1, BAD_REQUEST_RETRIES, response.text[:300])
            retry_payload = dict(payload, max_tokens=RETRY_MAX_TOKENS)
            if attempt == BAD_REQUEST_RETRIES - 1:
                retry_payload.pop("response_format", None)
            response = self._post_with_waits(retry_payload)

        if response.status_code == 429:
            raise LLMUpstreamError(
                "The language model is rate-limited (429). Wait a minute and try again."
            )
        if response.status_code in (401, 403):
            raise LLMAuthError("The language model rejected the API key (check LLM_API_KEY).")
        if response.status_code != 200:
            logger.error("LLM error %s: %s", response.status_code, response.text[:300])
            raise LLMUpstreamError(
                f"The language model service returned an error ({response.status_code})."
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
            return parse_json_object(content)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMUpstreamError("The language model returned an unreadable answer.") from error


    def _post_with_waits(self, payload: dict):
        """Send the request; on 429 wait (as the server asks) and send it again."""
        response = self._post(payload)
        for attempt in range(RATE_LIMIT_RETRIES):
            if response.status_code != 429:
                break
            wait = _rate_limit_wait(response, attempt)
            logger.warning("Rate limit reached, waiting %.0fs (retry %d/%d)",
                           wait, attempt + 1, RATE_LIMIT_RETRIES)
            time.sleep(wait)
            response = self._post(payload)
        return response


def _rate_limit_wait(response, attempt: int) -> float:
    """Seconds to wait: use the server's Retry-After header when it is there."""
    try:
        wait = float(response.headers.get("retry-after")) + 1
    except (TypeError, ValueError):
        wait = 15 * (attempt + 1)
    return min(wait, RATE_LIMIT_MAX_WAIT)


def parse_json_object(content: str) -> dict:
    """Parse the model's reply (tolerates ```json fences and extra text)."""
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object in the model output.")
    return json.loads(content[start:end + 1])


# ============================================================
# 2. Helpers
# ============================================================

def group_pages(pages: list[dict], section_words: int = SECTION_WORDS) -> list[list[dict]]:
    """Group consecutive pages into sections. A page is never split."""
    groups, current, words = [], [], 0
    for page in pages:
        text = page["text"].strip()
        if not text:                       # skip empty pages
            continue
        count = len(text.split())
        if current and words + count > section_words:
            groups.append(current)
            current, words = [], 0
        current.append(page)
        words += count
    if current:
        groups.append(current)
    return groups


MIN_LECTURE_WORDS = 30   # fewer words than this = the PDF has no real text


def ensure_has_text(groups: list[list[dict]]) -> None:
    """Stop early (before any LLM call) when the PDF is a scan or only has numbers."""
    words = sum(len(page["text"].split()) for group in groups for page in group)
    if words < MIN_LECTURE_WORDS:
        raise ValueError(
            "This PDF has almost no readable text. It may be a scanned or "
            "image-based file (OCR is not supported in version 1)."
        )


def section_text(group: list[dict]) -> str:
    return "\n\n".join(f"[Page {p['page_number']}]\n{p['text'].strip()}" for p in group)


def _clean_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _clean_definitions(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if isinstance(item, dict):
            term = str(item.get("term", "")).strip()
            definition = str(item.get("definition", "")).strip()
            if term and definition:
                result.append({"term": term, "definition": definition})
    return result


def normalize_section(data: dict, group: list[dict]) -> dict:
    """Make sure the section has every key, whatever the LLM returned."""
    return {
        "title": str(data.get("title", "")).strip(),
        "pages": [group[0]["page_number"], group[-1]["page_number"]],
        "summary": str(data.get("summary", "")).strip(),
        "main_topics": _clean_list(data.get("main_topics")),
        "important_points": _clean_list(data.get("important_points")),
        "key_definitions": _clean_definitions(data.get("key_definitions")),
    }


def _dedupe(items: list[str]) -> list[str]:
    seen, result = set(), []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


# ============================================================
# 3. The main function
# ============================================================

def summarize_lecture(pages: list[dict], language: str = "en",
                      llm=None, section_words: int = SECTION_WORDS) -> dict:
    """
    pages    : process_lecture(...)["pages"]
    language : "en" or "ar"  (the language of the summary)
    llm      : any object with generate_json(system_prompt, user_message) -> dict
               (default: SummaryLLM, which reads LLM_* from .env)
    Raises ValueError if the lecture has no text, LLMError if the LLM fails.
    """
    if language not in LANGUAGE_NAMES:
        raise ValueError('language must be "en" or "ar".')

    groups = group_pages(pages, section_words)
    if not groups:
        raise ValueError("There is no text to summarize.")
    ensure_has_text(groups)

    llm = llm or SummaryLLM()
    system_prompt = SYSTEM_PROMPT.replace("{language}", LANGUAGE_NAMES[language])

    sections = []
    for group in groups:
        data = llm.generate_json(system_prompt, section_text(group))
        sections.append(normalize_section(data, group))

    return {
        "language": language,
        "page_range": [groups[0][0]["page_number"], groups[-1][-1]["page_number"]],
        "main_topics": _dedupe([t for s in sections for t in s["main_topics"]]),
        "important_points": _dedupe([p for s in sections for p in s["important_points"]]),
        "key_definitions": _merge_definitions(sections),
        "sections": sections,
    }


def _merge_definitions(sections: list[dict]) -> list[dict]:
    seen, result = set(), []
    for section in sections:
        for item in section["key_definitions"]:
            key = item["term"].lower()
            if key not in seen:
                seen.add(key)
                result.append(item)
    return result


# ============================================================
# 4. Try it from the command line
# ============================================================

def _print_summary(summary: dict) -> None:
    print(f"\nPages {summary['page_range'][0]}-{summary['page_range'][1]}  |  language: {summary['language']}")
    print("\nMAIN TOPICS")
    for topic in summary["main_topics"]:
        print(f"  - {topic}")
    print("\nIMPORTANT POINTS")
    for point in summary["important_points"]:
        print(f"  - {point}")
    print("\nKEY DEFINITIONS")
    for item in summary["key_definitions"]:
        print(f"  - {item['term']}: {item['definition']}")
    print("\nSECTIONS")
    for section in summary["sections"]:
        print(f"\n  [{section['pages'][0]}-{section['pages'][1]}] {section['title']}")
        print(f"  {section['summary']}")


if __name__ == "__main__":
    import argparse

    from dotenv import load_dotenv

    from processing import LectureProcessingError, process_lecture

    load_dotenv()
    parser = argparse.ArgumentParser(description="Summarize a lecture PDF.")
    parser.add_argument("pdf", help="path to the lecture PDF")
    parser.add_argument("--lang", default="en", choices=["en", "ar"], help="summary language")
    args = parser.parse_args()

    try:
        lecture = process_lecture(args.pdf, "cli_test", include_extras=False)
        _print_summary(summarize_lecture(lecture["pages"], args.lang))
    except (LectureProcessingError, ValueError, LLMError) as error:
        print(f"Error: {error}")