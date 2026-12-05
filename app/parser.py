from collections.abc import Mapping
from typing import Any, TypedDict

from app.text import strip_text
from app.urls import canonical_url, parse_http_url


class SearchHit(TypedDict):
    title: str
    url: str
    snippet: str
    engines: list[str]
    category: str
    score: float
    published: str | None


def parse_search_response(search_response: Mapping[str, Any]) -> list[SearchHit]:
    raw_results = search_response.get("results", [])
    if not isinstance(raw_results, list):
        raise ValueError("search response 'results' must be a list")

    search_hits: list[SearchHit] = []
    seen_keys: set[str] = set()

    for raw_result in raw_results:
        if not isinstance(raw_result, Mapping):
            continue

        result_title = strip_text(raw_result.get("title"))
        result_url = strip_text(raw_result.get("url"))
        parsed_url = parse_http_url(result_url)
        if not result_title or parsed_url is None or not parsed_url.hostname:
            continue

        canonical_key = canonical_url(parsed_url)
        if canonical_key in seen_keys:
            continue
        seen_keys.add(canonical_key)

        published = strip_text(raw_result.get("publishedDate")) or strip_text(
            raw_result.get("pubdate")
        )
        search_hits.append(
            {
                "title": result_title,
                "url": result_url,
                "snippet": strip_text(raw_result.get("content")),
                "engines": _engines(raw_result),
                "category": strip_text(raw_result.get("category")),
                "score": _float(raw_result.get("score")),
                "published": published or None,
            }
        )

    return search_hits


def _float(numeric_value: object) -> float:
    return float(numeric_value) if isinstance(numeric_value, (int, float)) else 0.0


def _engines(raw_result: Mapping[str, Any]) -> list[str]:
    engines = raw_result.get("engines")
    if isinstance(engines, list):
        return [engine_name for engine_name in engines if isinstance(engine_name, str)]
    engine = raw_result.get("engine")
    return [engine] if isinstance(engine, str) else []
