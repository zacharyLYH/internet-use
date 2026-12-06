import logging
import os
import time
from typing import Any

import httpx

from app.defaults import SEARCH_TIMEOUT_S
from app.net import USER_AGENT, shared_client
from app.timing import elapsed_ms

SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:49731").rstrip("/")
HEADERS = {"User-Agent": USER_AGENT}
DEFAULT_PAGENO = 1
DEFAULT_TIMEOUT_S = SEARCH_TIMEOUT_S

logger = logging.getLogger(__name__)


class SearchError(RuntimeError):
    """Raised when the SearXNG search request fails."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _get_client() -> httpx.Client:
    return shared_client("search", timeout_s=DEFAULT_TIMEOUT_S, headers=HEADERS)


def fetch_search_response(
    query: str,
    pageno: int = DEFAULT_PAGENO,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Search SearXNG and return its raw JSON object."""
    query_text = query.strip()
    if not query_text:
        raise ValueError("query must not be empty")
    if pageno < 1:
        raise ValueError("pageno must be >= 1")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")

    started_at = time.monotonic()
    try:
        search_response = _request(query_text, pageno, timeout_s)
    except SearchError as exc:
        logger.warning(
            "search failed pageno=%d retryable=%s duration_ms=%d",
            pageno,
            exc.retryable,
            elapsed_ms(started_at),
        )
        raise
    raw_results = search_response.get("results")
    logger.info(
        "search pageno=%d results=%d duration_ms=%d",
        pageno,
        len(raw_results) if isinstance(raw_results, list) else 0,
        elapsed_ms(started_at),
    )
    return search_response


def _request(query_text: str, pageno: int, timeout_s: float) -> dict[str, Any]:
    try:
        search_reply = _get_client().get(
            f"{SEARXNG_URL}/search",
            params={"q": query_text, "format": "json", "pageno": pageno},
            timeout=timeout_s,
        )
        search_reply.raise_for_status()
        search_payload = search_reply.json()
    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        raise SearchError(
            "search request failed", retryable=status_code == 429 or status_code >= 500
        ) from exc
    except httpx.HTTPError as exc:
        raise SearchError("search request failed") from exc
    except ValueError as exc:
        raise SearchError(
            "search response was not valid JSON", retryable=False
        ) from exc
    if not isinstance(search_payload, dict):
        raise SearchError(
            "search response was not a JSON object", retryable=False
        )
    return search_payload
