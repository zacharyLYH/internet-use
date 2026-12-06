import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from app.defaults import LLM_FILTER_TIMEOUT_S
from app.net import shared_client
from app.parser import SearchHit
from app.text import one_line
from app.timing import elapsed_ms

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
LLM_BASE_URL = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_MODEL)
DEFAULT_TIMEOUT_S = LLM_FILTER_TIMEOUT_S
MAX_SNIPPET_CHARS = 400
MAX_TOKENS = 1500
MAX_CANDIDATES = 20
# Some gateways reject strict JSON schema instead of ignoring it.
STRUCTURED_OUTPUT_REJECTIONS = frozenset({400, 404, 422})

RelevanceErrorCode = Literal[
    "llm_not_configured",
    "llm_request_failed",
    "llm_invalid_response",
    "llm_structured_output_unsupported",
    "llm_empty_selection",
]

SYSTEM_PROMPT = (
    "Choose the numbered search results that could help answer the query. "
    "Return only their numbers. Do not guess."
)

RELEVANCE_SCHEMA: dict[str, Any] = {
    "name": "relevant_links",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "keep": {
                "type": "array",
                "items": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_CANDIDATES,
                },
                "description": "Numbers of relevant results.",
            }
        },
        "required": ["keep"],
        "additionalProperties": False,
    },
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RelevanceSelection:
    keep: frozenset[str]


@dataclass(frozen=True, slots=True)
class RelevanceFailure:
    error_code: RelevanceErrorCode


RelevanceOutcome = RelevanceSelection | RelevanceFailure


def is_configured() -> bool:
    """True when an endpoint, a model, and an API key are all present."""
    return bool(LLM_BASE_URL and LLM_MODEL and LLM_API_KEY)


def select_relevant_hits(
    query: str,
    hits: Sequence[SearchHit],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> RelevanceOutcome:
    query_text = query.strip()
    candidate_hits = list(hits)[:MAX_CANDIDATES]
    if not query_text:
        raise ValueError("query must not be empty")
    if not candidate_hits:
        raise ValueError("hits must not be empty")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    if not LLM_API_KEY:
        logger.warning("relevance filter enabled without LLM_API_KEY")
        return RelevanceFailure("llm_not_configured")

    started_at = time.monotonic()
    try:
        reply_content = _post_chat(query_text, candidate_hits, timeout_s=timeout_s)
        kept_urls = _match_urls(reply_content, candidate_hits)
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        if status_code in STRUCTURED_OUTPUT_REJECTIONS:
            logger.warning("structured output rejected status=%s", status_code)
            return RelevanceFailure("llm_structured_output_unsupported")
        logger.warning("relevance request failed status=%s", status_code)
        return RelevanceFailure("llm_request_failed")
    except httpx.HTTPError as exc:
        logger.warning("relevance request error=%s", type(exc).__name__)
        return RelevanceFailure("llm_request_failed")
    except ValueError as exc:
        logger.warning("relevance response invalid reason=%s", exc)
        return RelevanceFailure("llm_invalid_response")

    if not kept_urls:
        # An empty selection is treated as a filter failure: keep every hit.
        logger.warning(
            "relevance selection was empty candidate_count=%d, failing open",
            len(candidate_hits),
        )
        return RelevanceFailure("llm_empty_selection")

    logger.info(
        "relevance candidate_count=%d kept=%d dropped=%d duration_ms=%d",
        len(candidate_hits),
        len(kept_urls),
        len(candidate_hits) - len(kept_urls),
        elapsed_ms(started_at),
    )
    return RelevanceSelection(frozenset(kept_urls))


def _post_chat(
    query_text: str, candidate_hits: Sequence[SearchHit], *, timeout_s: float
) -> str:
    request_body: dict[str, Any] = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(query_text, candidate_hits)},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": RELEVANCE_SCHEMA,
        },
    }
    reply_payload = _json_body(_post(request_body, timeout_s))
    reply_content = _message_content(reply_payload)
    if reply_content.strip():
        return reply_content

    # Reasoning models can spend the whole budget thinking before answering.
    logger.warning("empty relevance reply, retrying without max_tokens")
    retry_body = {
        field_name: field_value
        for field_name, field_value in request_body.items()
        if field_name != "max_tokens"
    }
    reply_payload = _json_body(_post(retry_body, timeout_s))
    reply_content = _message_content(reply_payload)
    if not reply_content.strip():
        raise ValueError("message content was empty")
    return reply_content


def _post(request_body: dict[str, Any], timeout_s: float) -> httpx.Response:
    http_response = _get_client().post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json=request_body,
        timeout=timeout_s,
    )
    http_response.raise_for_status()
    return http_response


def _json_body(http_response: httpx.Response) -> Mapping[str, Any]:
    reply_payload = http_response.json()
    if not isinstance(reply_payload, Mapping):
        raise ValueError("response was not a JSON object")
    return reply_payload


def _message_content(reply_payload: Mapping[str, Any]) -> str:
    choices = reply_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response had no choices")
    choice = choices[0]
    if not isinstance(choice, Mapping):
        raise ValueError("choice was not an object")
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("choice had no message")
    message_content = message.get("content")
    return message_content if isinstance(message_content, str) else ""


def _match_urls(reply_content: str, candidate_hits: Sequence[SearchHit]) -> set[str]:
    parsed_reply = _json_object(reply_content)
    result_numbers = parsed_reply.get("keep")
    if not isinstance(result_numbers, list):
        raise ValueError("response had no keep list")

    kept_urls: set[str] = set()
    for result_number in result_numbers:
        if isinstance(result_number, bool) or not isinstance(result_number, int):
            raise ValueError("keep entries must be result numbers")
        if 1 <= result_number <= len(candidate_hits):
            kept_urls.add(candidate_hits[result_number - 1]["url"])
    if result_numbers and not kept_urls:
        raise ValueError("no returned number matched a candidate")
    return kept_urls


def _json_object(reply_content: str) -> dict[str, Any]:
    candidate_text = reply_content.strip()
    if candidate_text.startswith("```"):
        candidate_text = candidate_text.strip("`").strip()
        if candidate_text[:4].lower() == "json":
            candidate_text = candidate_text[4:]
    start_index = candidate_text.find("{")
    end_index = candidate_text.rfind("}")
    if start_index == -1 or end_index <= start_index:
        raise ValueError("response contained no JSON object")
    parsed_reply = json.loads(candidate_text[start_index : end_index + 1])
    if not isinstance(parsed_reply, dict):
        raise ValueError("response JSON was not an object")
    return parsed_reply


def _user_prompt(query_text: str, candidate_hits: Sequence[SearchHit]) -> str:
    prompt_lines = [f"Query: {query_text}", "", "Results:"]
    for index, candidate_hit in enumerate(candidate_hits, start=1):
        prompt_lines.append(f"{index}. {_clip(candidate_hit['title'])}")
        snippet_text = _clip(candidate_hit["snippet"])
        if snippet_text:
            prompt_lines.append(f"   snippet: {snippet_text}")
    return "\n".join(prompt_lines)


def _clip(snippet_text: str) -> str:
    return one_line(snippet_text)[:MAX_SNIPPET_CHARS]


def _get_client() -> httpx.Client:
    return shared_client("relevance", timeout_s=DEFAULT_TIMEOUT_S)

