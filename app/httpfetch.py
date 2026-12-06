"""Plain HTTP text extraction, tried before the browser and yt-dlp.

Two transports: a plain GET through the trafilatura cleaner, and the platform's
public JSON when the HTML is walled (Reddit, Hacker News). Every redirect hop is
re-checked against the public-address policy.
"""

import html
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import SplitResult, parse_qs, urljoin

import httpx

from app.cleaner import CleanFailure, clean_to_markdown
from app.defaults import HTTP_TIMEOUT_S
from app.net import HTML_CONTENT_TYPES, USER_AGENT, is_public_http_url, shared_client
from app.text import clip_line, join_facts, one_line, strip_text
from app.timing import elapsed_ms
from app.urls import host_matches, parse_http_url

REDDIT_DOMAINS = ("reddit.com", "redd.it")
HACKER_NEWS_DOMAINS = ("news.ycombinator.com",)

REDDIT_URL = "https://www.reddit.com"
HACKER_NEWS_URL = "https://hacker-news.firebaseio.com/v0"

DEFAULT_TIMEOUT_S = HTTP_TIMEOUT_S
MAX_REDIRECTS = 3
MAX_COMMENTS = 20
MAX_COMMENT_CHARS = 1500
MAX_TITLE_CHARS = 300
MIN_META_CHARS = 20
MAX_META_CHARS = 2000

_TAG = re.compile(r"<[^>]+>")
_POST_ID = re.compile(r"^[A-Za-z0-9]{3,20}$")
_OG_TITLE = re.compile(
    r"""<meta[^>]+(?:property|name)=["'](?:og|twitter):title["'][^>]+"""
    r"""content=["']([^"']+)["']""",
    re.IGNORECASE,
)
_TITLE_TAG = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_OG_DESCRIPTION = re.compile(
    r"""<meta[^>]+(?:property|name)=["'](?:og|twitter):description["'][^>]+"""
    r"""content=["']([^"']+)["']""",
    re.IGNORECASE,
)
_META_DESCRIPTION = re.compile(
    r"""<meta[^>]+name=["']description["'][^>]+content=["']([^"']+)["']""",
    re.IGNORECASE,
)

HttpSource = Literal["http", "reddit_json", "hacker_news"]
HttpErrorCode = Literal[
    "http_invalid_url",
    "http_blocked_destination",
    "http_not_found",
    "http_blocked",
    "http_unavailable",
    "http_empty",
]

MESSAGES: dict[HttpErrorCode, str] = {
    "http_invalid_url": "URL must be an absolute http(s) URL without credentials.",
    "http_blocked_destination": "Destination is not permitted.",
    "http_not_found": "The page could not be found.",
    "http_blocked": "The site refused the request.",
    "http_unavailable": "The site did not respond.",
    "http_empty": "The page had no readable text.",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HttpSuccess:
    requested_url: str
    final_url: str
    title: str
    markdown: str
    source: HttpSource


@dataclass(frozen=True, slots=True)
class HttpFailure:
    requested_url: str
    error_code: HttpErrorCode
    message: str


HttpOutcome = HttpSuccess | HttpFailure


class _PlatformError(Exception):
    """A platform JSON call failed; the caller turns it into an outcome."""

    def __init__(self, code: HttpErrorCode) -> None:
        super().__init__(MESSAGES[code])
        self.code: HttpErrorCode = code


def extract_http_text(
    requested_url: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> HttpOutcome:
    """Read a URL as prose over plain HTTP, then try its JSON API."""
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    started_at = time.monotonic()
    http_outcome = _extract(requested_url, timeout_s, client)
    _log_outcome(requested_url, http_outcome, started_at)
    return http_outcome


def _extract(
    requested_url: str, timeout_s: float, client: httpx.Client | None
) -> HttpOutcome:
    parsed_url = parse_http_url(requested_url)
    if parsed_url is None or parsed_url.hostname is None:
        return _failure(requested_url, "http_invalid_url")
    if not is_public_http_url(requested_url):
        return _failure(requested_url, "http_blocked_destination")

    http_client = client or shared_client("httpfetch", timeout_s=DEFAULT_TIMEOUT_S)
    page_outcome = _http_page(http_client, requested_url, timeout_s)
    if isinstance(page_outcome, HttpSuccess) and page_outcome.markdown:
        return page_outcome
    try:
        platform_outcome = _json_page(http_client, requested_url, parsed_url, timeout_s)
    except _PlatformError as exc:
        platform_outcome = _failure(requested_url, exc.code)
    if platform_outcome is not None:
        return platform_outcome
    if isinstance(page_outcome, HttpFailure):
        return page_outcome
    return _failure(requested_url, "http_empty")


def _log_outcome(requested_url: str, http_outcome: HttpOutcome, started_at: float) -> None:
    parsed_url = parse_http_url(requested_url)
    hostname = (parsed_url.hostname or "") if parsed_url is not None else ""
    duration_ms = elapsed_ms(started_at)
    if isinstance(http_outcome, HttpSuccess):
        logger.info(
            "http host=%s source=%s chars=%d duration_ms=%d",
            hostname,
            http_outcome.source,
            len(http_outcome.markdown),
            duration_ms,
        )
    else:
        logger.info(
            "http host=%s error=%s duration_ms=%d",
            hostname,
            http_outcome.error_code,
            duration_ms,
        )


def _failure(requested_url: str, error_code: HttpErrorCode) -> HttpFailure:
    return HttpFailure(requested_url, error_code, MESSAGES[error_code])


def _status_error(status_code: int) -> HttpErrorCode | None:
    """Map a response status to an error code, or None when it is usable."""
    if status_code in (401, 403, 429):
        return "http_blocked"
    if status_code == 404:
        return "http_not_found"
    if status_code >= 400:
        return "http_unavailable"
    return None


def _http_page(
    http_client: httpx.Client, requested_url: str, timeout_s: float
) -> HttpOutcome:
    """Plain HTTP GET plus the normal cleaner. No browser, no JavaScript."""
    try:
        main_response = _follow(http_client, requested_url, timeout_s)
    except httpx.HTTPError:
        return _failure(requested_url, "http_unavailable")
    if isinstance(main_response, HttpFailure):
        return main_response

    final_url = str(main_response.url)
    clean_outcome = clean_to_markdown(main_response.text, final_url)
    if isinstance(clean_outcome, CleanFailure):
        return _failure(requested_url, "http_unavailable")
    return HttpSuccess(
        requested_url=requested_url,
        final_url=final_url,
        title=_page_title(main_response.text),
        markdown=clean_outcome.markdown_content or _meta_markdown(main_response.text),
        source="http",
    )


def _follow(
    http_client: httpx.Client, requested_url: str, timeout_s: float
) -> httpx.Response | HttpFailure:
    """GET with a small redirect budget, re-checking every hop's destination."""
    current_url = requested_url
    for _ in range(MAX_REDIRECTS + 1):
        if not is_public_http_url(current_url):
            return _failure(requested_url, "http_blocked_destination")
        main_response = http_client.get(
            current_url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            },
            timeout=timeout_s,
            follow_redirects=False,
        )
        if main_response.is_redirect:
            redirect_location = main_response.headers.get("location", "")
            if not redirect_location:
                return _failure(requested_url, "http_unavailable")
            current_url = urljoin(current_url, redirect_location)
            continue
        status_error = _status_error(main_response.status_code)
        if status_error is not None:
            return _failure(requested_url, status_error)
        document_content_type = (main_response.headers.get("content-type") or "").split(";")[0]
        if document_content_type.strip() not in ("", *HTML_CONTENT_TYPES):
            return _failure(requested_url, "http_unavailable")
        return main_response
    return _failure(requested_url, "http_unavailable")


def _meta_markdown(raw_html: str) -> str:
    """Short posts can fall below the cleaner's minimum; keep their summary."""
    head_html = raw_html[:20000]
    for meta_pattern in (_OG_DESCRIPTION, _META_DESCRIPTION):
        meta_match = meta_pattern.search(head_html)
        if meta_match is None:
            continue
        summary_text = one_line(html.unescape(meta_match.group(1)))
        if len(summary_text) >= MIN_META_CHARS:
            return clip_line(summary_text, MAX_META_CHARS)
    return ""


def _page_title(raw_html: str) -> str:
    head_html = raw_html[:20000]
    title_match = _OG_TITLE.search(head_html) or _TITLE_TAG.search(head_html)
    if title_match is None:
        return ""
    return clip_line(one_line(html.unescape(title_match.group(1))), MAX_TITLE_CHARS)


def _json_page(
    http_client: httpx.Client, requested_url: str, parsed_url: SplitResult, timeout_s: float
) -> HttpOutcome | None:
    """Platform JSON for hosts whose HTML is walled. None when unsupported."""
    hostname = parsed_url.hostname or ""
    if host_matches(hostname, REDDIT_DOMAINS):
        reddit_post_id = _reddit_id(hostname, parsed_url.path)
        if reddit_post_id is None:
            return None
        return _reddit_post(http_client, requested_url, reddit_post_id, timeout_s)
    if host_matches(hostname, HACKER_NEWS_DOMAINS):
        hn_item_id = _hacker_news_id(parsed_url.path, parsed_url.query)
        if hn_item_id is None:
            return None
        return _hacker_news_post(http_client, requested_url, hn_item_id, timeout_s)
    return None


def _reddit_id(host: str, path: str) -> str | None:
    path_segments = [segment for segment in path.split("/") if segment]
    if host_matches(host, ("redd.it",)):
        return path_segments[0] if path_segments and _POST_ID.match(path_segments[0]) else None
    for index, segment in enumerate(path_segments):
        if segment != "comments" or index + 1 >= len(path_segments):
            continue
        candidate_id = path_segments[index + 1]
        if _POST_ID.match(candidate_id):
            return candidate_id
    return None


def _hacker_news_id(path: str, url_query: str) -> str | None:
    if not path.startswith("/item"):
        return None
    id_values = parse_qs(url_query).get("id", [])
    candidate_id = id_values[0] if id_values else ""
    return candidate_id if candidate_id.isdigit() else None


def _reddit_post(
    http_client: httpx.Client, requested_url: str, post_id: str, timeout_s: float
) -> HttpOutcome:
    thread_payload = _json(
        http_client,
        f"{REDDIT_URL}/comments/{post_id}.json",
        params={"limit": str(MAX_COMMENTS), "raw_json": "1", "depth": "1"},
        timeout_s=timeout_s,
    )
    post_data = _reddit_post_data(thread_payload)
    if post_data is None:
        return _failure(requested_url, "http_not_found")

    title = clip_line(
        strip_text(post_data.get("title")) or f"Reddit post {post_id}", MAX_TITLE_CHARS
    )
    author = strip_text(post_data.get("author"))
    permalink = strip_text(post_data.get("permalink"))
    final_url = f"{REDDIT_URL}{permalink}" if permalink else requested_url
    external_link = strip_text(post_data.get("url_overridden_by_dest")) or strip_text(
        post_data.get("url")
    )
    return _post_page(
        url=requested_url,
        final_url=final_url,
        title=title,
        facts=join_facts(
            (
                strip_text(post_data.get("subreddit_name_prefixed")) or "reddit",
                f"u/{author}" if author else "",
                _count_fact(post_data.get("score"), "point", "points"),
                _count_fact(post_data.get("num_comments"), "comment", "comments"),
                _date_unix(post_data.get("created_utc")),
            )
        ),
        link=external_link if external_link != final_url else "",
        body=_html_text(post_data.get("selftext")),
        comments=_reddit_comments(thread_payload),
        source="reddit_json",
    )


def _reddit_post_data(thread_payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    thread_listings = thread_payload.get("_listings")
    if not isinstance(thread_listings, list) or not thread_listings:
        return None
    post_children = _mapping(_mapping(thread_listings[0]).get("data")).get("children")
    if not isinstance(post_children, list) or not post_children:
        return None
    return _mapping(_mapping(post_children[0]).get("data")) or None


def _reddit_comments(thread_payload: Mapping[str, Any]) -> list[str]:
    thread_listings = thread_payload.get("_listings")
    if not isinstance(thread_listings, list) or len(thread_listings) < 2:
        return []
    comment_children = _mapping(_mapping(thread_listings[1]).get("data")).get("children")
    if not isinstance(comment_children, list):
        return []
    comment_lines: list[str] = []
    for comment_child in comment_children:
        if len(comment_lines) >= MAX_COMMENTS:
            break
        comment_entry = _mapping(comment_child)
        if strip_text(comment_entry.get("kind")) != "t1":
            continue
        comment_data = _mapping(comment_entry.get("data"))
        comment_body = _html_text(comment_data.get("body"))
        if not comment_body:
            continue
        author = strip_text(comment_data.get("author"))
        score = _count_fact(comment_data.get("score"), "point", "points")
        comment_lines.append(
            _comment_line(f"u/{author}" if author else "", score, comment_body)
        )
    return comment_lines


def _hacker_news_post(
    http_client: httpx.Client, requested_url: str, item_id: str, timeout_s: float
) -> HttpOutcome:
    item_payload = _json(
        http_client,
        f"{HACKER_NEWS_URL}/item/{item_id}.json",
        params=None,
        timeout_s=timeout_s,
    )
    if not strip_text(item_payload.get("title")) and not strip_text(item_payload.get("text")):
        return _failure(requested_url, "http_not_found")

    title = clip_line(
        strip_text(item_payload.get("title")) or f"Hacker News item {item_id}",
        MAX_TITLE_CHARS,
    )
    final_url = f"https://news.ycombinator.com/item?id={item_id}"
    author = strip_text(item_payload.get("by"))
    return _post_page(
        url=requested_url,
        final_url=final_url,
        title=title,
        facts=join_facts(
            (
                f"by {author}" if author else "",
                _count_fact(item_payload.get("score"), "point", "points"),
                _count_fact(item_payload.get("descendants"), "comment", "comments"),
                _date_unix(item_payload.get("time")),
            )
        ),
        link=strip_text(item_payload.get("url")),
        body=_html_text(item_payload.get("text")),
        comments=_hacker_news_comments(http_client, item_payload, timeout_s),
        source="hacker_news",
    )


def _hacker_news_comments(
    http_client: httpx.Client, item_payload: Mapping[str, Any], timeout_s: float
) -> list[str]:
    child_item_ids = item_payload.get("kids")
    if not isinstance(child_item_ids, list):
        return []
    comment_lines: list[str] = []
    for child_item_id in child_item_ids:
        if len(comment_lines) >= MAX_COMMENTS:
            break
        if not isinstance(child_item_id, int):
            continue
        try:
            comment_payload = _json(
                http_client,
                f"{HACKER_NEWS_URL}/item/{child_item_id}.json",
                params=None,
                timeout_s=timeout_s,
            )
        except _PlatformError:
            logger.debug(
                "hacker news comment unavailable item=%s", child_item_id, exc_info=True
            )
            continue
        comment_body = _html_text(comment_payload.get("text"))
        if comment_body:
            comment_lines.append(
                _comment_line(strip_text(comment_payload.get("by")), "", comment_body)
            )
    return comment_lines


def _comment_line(author: str, score_text: str, comment_body: str) -> str:
    """One comment as a markdown bullet, e.g. ``- **u/bob** (5 points): ...``."""
    line_label = f"- **{author}**" if author else "- **comment**"
    if score_text:
        line_label = f"{line_label} ({score_text})"
    return f"{line_label}: {comment_body}"


def _json(
    http_client: httpx.Client,
    request_url: str,
    *,
    params: Mapping[str, str] | None,
    timeout_s: float,
) -> Mapping[str, Any]:
    try:
        http_response = http_client.get(
            request_url,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=timeout_s,
        )
    except httpx.HTTPError as exc:
        raise _PlatformError("http_unavailable") from exc
    status_error = _status_error(http_response.status_code)
    if status_error is not None:
        raise _PlatformError(status_error)
    try:
        reply_payload: Any = http_response.json()
    except ValueError as exc:
        raise _PlatformError("http_unavailable") from exc
    if isinstance(reply_payload, list):
        # Reddit answers a thread as [post listing, comment listing].
        return {"_listings": reply_payload}
    if not isinstance(reply_payload, Mapping):
        raise _PlatformError("http_unavailable")
    return reply_payload


def _post_page(
    *,
    url: str,
    final_url: str,
    title: str,
    facts: str,
    link: str,
    body: str,
    comments: list[str],
    source: HttpSource,
) -> HttpSuccess:
    markdown_lines = [f"# {title}"]
    if facts:
        markdown_lines.extend(("", facts))
    if link:
        markdown_lines.extend(("", f"Link: {link}"))
    if body:
        markdown_lines.extend(("", body))
    if comments:
        markdown_lines.extend(("", "## Comments", "", *comments))
    markdown_lines.extend(("", final_url))
    return HttpSuccess(
        requested_url=url,
        final_url=final_url,
        title=title,
        markdown="\n".join(markdown_lines).strip(),
        source=source,
    )


def _mapping(candidate: object) -> Mapping[str, Any]:
    return candidate if isinstance(candidate, Mapping) else {}


def _html_text(raw_text: object) -> str:
    plain_text = html.unescape(_TAG.sub(" ", strip_text(raw_text)))
    return clip_line(one_line(plain_text), MAX_COMMENT_CHARS)


def _date_unix(unix_seconds: object) -> str:
    if not isinstance(unix_seconds, (int, float)):
        return ""
    try:
        return datetime.fromtimestamp(float(unix_seconds), tz=UTC).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return ""


def _count_fact(count: object, singular_label: str, plural_label: str) -> str:
    if not isinstance(count, int) or count < 0:
        return ""
    return f"{count} {singular_label if count == 1 else plural_label}"
