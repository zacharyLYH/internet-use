"""Plain HTTP text extraction, tried before the browser and yt-dlp.

A curl-equivalent GET is by far the cheapest transport: most articles and
server-rendered community pages (including X/Twitter threads) come back as
readable prose in about a second. So it runs first for every URL that is not a
media-only host, and the browser or yt-dlp only run when it comes up short.

Two cheap transports live here:

1. A plain HTTP GET through the same trafilatura cleaner used for rendered
   pages, with metadata fallbacks for very short posts.
2. The platform's public JSON when the HTML is walled (Reddit threads, Hacker
   News items). No credentials and no third-party mirrors.

The request is only made for URLs that resolve to public addresses, and every
redirect hop is re-checked, so this cannot be used to reach internal services.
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
from app.fetcher import is_public_http_url
from app.text import clip_line, join_facts, one_line, strip_text
from app.timing import elapsed_ms
from app.urls import host_matches, parse_http_url

REDDIT_DOMAINS = ("reddit.com", "redd.it")
HACKER_NEWS_DOMAINS = ("news.ycombinator.com",)

REDDIT_URL = "https://www.reddit.com"
HACKER_NEWS_URL = "https://hacker-news.firebaseio.com/v0"

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"
)
HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")
DEFAULT_TIMEOUT_S = 10.0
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

_client: httpx.Client | None = None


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
        self.code = code


def extract_http_text(
    url: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: httpx.Client | None = None,
) -> HttpOutcome:
    """Read a URL as prose over plain HTTP, then try its JSON API."""
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    started = time.monotonic()
    outcome = _extract(url, timeout_s, client)
    _log_outcome(url, outcome, started)
    return outcome


def _extract(
    url: str, timeout_s: float, client: httpx.Client | None
) -> HttpOutcome:
    parsed = parse_http_url(url)
    if parsed is None or parsed.hostname is None:
        return _failure(url, "http_invalid_url")
    if not is_public_http_url(url):
        return _failure(url, "http_blocked_destination")

    http = client or _get_client()
    page = _http_page(http, url, timeout_s)
    if isinstance(page, HttpSuccess) and page.markdown:
        return page
    try:
        api = _json_page(http, url, parsed, timeout_s)
    except _PlatformError as exc:
        api = _failure(url, exc.code)
    if api is not None:
        return api
    if isinstance(page, HttpFailure):
        return page
    return _failure(url, "http_empty")


def _log_outcome(url: str, outcome: HttpOutcome, started: float) -> None:
    parsed = parse_http_url(url)
    host = (parsed.hostname or "") if parsed is not None else ""
    duration_ms = elapsed_ms(started)
    if isinstance(outcome, HttpSuccess):
        logger.info(
            "http host=%s source=%s chars=%d duration_ms=%d",
            host,
            outcome.source,
            len(outcome.markdown),
            duration_ms,
        )
    else:
        logger.info(
            "http host=%s error=%s duration_ms=%d",
            host,
            outcome.error_code,
            duration_ms,
        )


def _get_client() -> httpx.Client:
    """Shared client. Redirects stay on for the JSON calls; the HTML GET turns
    them off per request so every hop can be vetted."""
    global _client
    if _client is None:
        _client = httpx.Client(timeout=DEFAULT_TIMEOUT_S, follow_redirects=True)
    return _client


def _failure(url: str, code: HttpErrorCode) -> HttpFailure:
    return HttpFailure(url, code, MESSAGES[code])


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
    client: httpx.Client, url: str, timeout_s: float
) -> HttpOutcome:
    """Plain HTTP GET plus the normal cleaner. No browser, no JavaScript."""
    try:
        response = _follow(client, url, timeout_s)
    except httpx.HTTPError:
        return _failure(url, "http_unavailable")
    if isinstance(response, HttpFailure):
        return response

    final_url = str(response.url)
    cleaned = clean_to_markdown(response.text, final_url)
    if isinstance(cleaned, CleanFailure):
        return _failure(url, "http_unavailable")
    return HttpSuccess(
        requested_url=url,
        final_url=final_url,
        title=_page_title(response.text),
        markdown=cleaned.markdown_content or _meta_markdown(response.text),
        source="http",
    )


def _follow(
    client: httpx.Client, url: str, timeout_s: float
) -> httpx.Response | HttpFailure:
    """GET with a small redirect budget, re-checking every hop's destination."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        if not is_public_http_url(current):
            return _failure(url, "http_blocked_destination")
        response = client.get(
            current,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            },
            timeout=timeout_s,
            follow_redirects=False,
        )
        if response.is_redirect:
            location = response.headers.get("location", "")
            if not location:
                return _failure(url, "http_unavailable")
            current = urljoin(current, location)
            continue
        error = _status_error(response.status_code)
        if error is not None:
            return _failure(url, error)
        content_type = (response.headers.get("content-type") or "").split(";")[0]
        if content_type.strip() not in ("", *HTML_CONTENT_TYPES):
            return _failure(url, "http_unavailable")
        return response
    return _failure(url, "http_unavailable")


def _meta_markdown(raw_html: str) -> str:
    """Short posts can fall below the cleaner's minimum; keep their summary."""
    head = raw_html[:20000]
    for pattern in (_OG_DESCRIPTION, _META_DESCRIPTION):
        match = pattern.search(head)
        if match is None:
            continue
        text = one_line(html.unescape(match.group(1)))
        if len(text) >= MIN_META_CHARS:
            return clip_line(text, MAX_META_CHARS)
    return ""


def _page_title(raw_html: str) -> str:
    head = raw_html[:20000]
    match = _OG_TITLE.search(head) or _TITLE_TAG.search(head)
    if match is None:
        return ""
    return clip_line(one_line(html.unescape(match.group(1))), MAX_TITLE_CHARS)


def _json_page(
    client: httpx.Client, url: str, parsed: SplitResult, timeout_s: float
) -> HttpOutcome | None:
    """Platform JSON for hosts whose HTML is walled. None when unsupported."""
    host = parsed.hostname or ""
    if host_matches(host, REDDIT_DOMAINS):
        post_id = _reddit_id(host, parsed.path)
        if post_id is None:
            return None
        return _reddit_post(client, url, post_id, timeout_s)
    if host_matches(host, HACKER_NEWS_DOMAINS):
        item_id = _hacker_news_id(parsed.path, parsed.query)
        if item_id is None:
            return None
        return _hacker_news_post(client, url, item_id, timeout_s)
    return None


def _reddit_id(host: str, path: str) -> str | None:
    segments = [segment for segment in path.split("/") if segment]
    if host_matches(host, ("redd.it",)):
        return segments[0] if segments and _POST_ID.match(segments[0]) else None
    for index, segment in enumerate(segments):
        if segment != "comments" or index + 1 >= len(segments):
            continue
        candidate = segments[index + 1]
        if _POST_ID.match(candidate):
            return candidate
    return None


def _hacker_news_id(path: str, query: str) -> str | None:
    if not path.startswith("/item"):
        return None
    values = parse_qs(query).get("id", [])
    candidate = values[0] if values else ""
    return candidate if candidate.isdigit() else None


def _reddit_post(
    client: httpx.Client, url: str, post_id: str, timeout_s: float
) -> HttpOutcome:
    payload = _json(
        client,
        f"{REDDIT_URL}/comments/{post_id}.json",
        params={"limit": str(MAX_COMMENTS), "raw_json": "1", "depth": "1"},
        timeout_s=timeout_s,
    )
    post = _reddit_post_data(payload)
    if post is None:
        return _failure(url, "http_not_found")

    title = clip_line(
        strip_text(post.get("title")) or f"Reddit post {post_id}", MAX_TITLE_CHARS
    )
    author = strip_text(post.get("author"))
    permalink = strip_text(post.get("permalink"))
    final_url = f"{REDDIT_URL}{permalink}" if permalink else url
    external = strip_text(post.get("url_overridden_by_dest")) or strip_text(
        post.get("url")
    )
    return _post_page(
        url=url,
        final_url=final_url,
        title=title,
        facts=join_facts(
            (
                strip_text(post.get("subreddit_name_prefixed")) or "reddit",
                f"u/{author}" if author else "",
                _count_fact(post.get("score"), "point", "points"),
                _count_fact(post.get("num_comments"), "comment", "comments"),
                _date_unix(post.get("created_utc")),
            )
        ),
        link=external if external != final_url else "",
        body=_html_text(post.get("selftext")),
        comments=_reddit_comments(payload),
        source="reddit_json",
    )


def _reddit_post_data(payload: Mapping[str, Any]) -> Mapping[str, Any] | None:
    listings = payload.get("_listings")
    if not isinstance(listings, list) or not listings:
        return None
    children = _mapping(_mapping(listings[0]).get("data")).get("children")
    if not isinstance(children, list) or not children:
        return None
    return _mapping(_mapping(children[0]).get("data")) or None


def _reddit_comments(payload: Mapping[str, Any]) -> list[str]:
    listings = payload.get("_listings")
    if not isinstance(listings, list) or len(listings) < 2:
        return []
    children = _mapping(_mapping(listings[1]).get("data")).get("children")
    if not isinstance(children, list):
        return []
    lines: list[str] = []
    for child in children:
        if len(lines) >= MAX_COMMENTS:
            break
        entry = _mapping(child)
        if strip_text(entry.get("kind")) != "t1":
            continue
        data = _mapping(entry.get("data"))
        body = _html_text(data.get("body"))
        if not body:
            continue
        author = strip_text(data.get("author"))
        score = _count_fact(data.get("score"), "point", "points")
        lines.append(_comment_line(f"u/{author}" if author else "", score, body))
    return lines


def _hacker_news_post(
    client: httpx.Client, url: str, item_id: str, timeout_s: float
) -> HttpOutcome:
    story = _json(
        client,
        f"{HACKER_NEWS_URL}/item/{item_id}.json",
        params=None,
        timeout_s=timeout_s,
    )
    if not strip_text(story.get("title")) and not strip_text(story.get("text")):
        return _failure(url, "http_not_found")

    title = clip_line(
        strip_text(story.get("title")) or f"Hacker News item {item_id}",
        MAX_TITLE_CHARS,
    )
    final_url = f"https://news.ycombinator.com/item?id={item_id}"
    author = strip_text(story.get("by"))
    return _post_page(
        url=url,
        final_url=final_url,
        title=title,
        facts=join_facts(
            (
                f"by {author}" if author else "",
                _count_fact(story.get("score"), "point", "points"),
                _count_fact(story.get("descendants"), "comment", "comments"),
                _date_unix(story.get("time")),
            )
        ),
        link=strip_text(story.get("url")),
        body=_html_text(story.get("text")),
        comments=_hacker_news_comments(client, story, timeout_s),
        source="hacker_news",
    )


def _hacker_news_comments(
    client: httpx.Client, story: Mapping[str, Any], timeout_s: float
) -> list[str]:
    kids = story.get("kids")
    if not isinstance(kids, list):
        return []
    lines: list[str] = []
    for kid in kids:
        if len(lines) >= MAX_COMMENTS:
            break
        if not isinstance(kid, int):
            continue
        try:
            comment = _json(
                client,
                f"{HACKER_NEWS_URL}/item/{kid}.json",
                params=None,
                timeout_s=timeout_s,
            )
        except _PlatformError:
            continue
        body = _html_text(comment.get("text"))
        if body:
            lines.append(_comment_line(strip_text(comment.get("by")), "", body))
    return lines


def _comment_line(author: str, score: str, body: str) -> str:
    """One comment as a markdown bullet, e.g. ``- **u/bob** (5 points): ...``."""
    label = f"- **{author}**" if author else "- **comment**"
    if score:
        label = f"{label} ({score})"
    return f"{label}: {body}"


def _json(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, str] | None,
    timeout_s: float,
) -> Mapping[str, Any]:
    try:
        response = client.get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=timeout_s,
        )
    except httpx.HTTPError as exc:
        raise _PlatformError("http_unavailable") from exc
    error = _status_error(response.status_code)
    if error is not None:
        raise _PlatformError(error)
    try:
        payload: Any = response.json()
    except ValueError as exc:
        raise _PlatformError("http_unavailable") from exc
    if isinstance(payload, list):
        # Reddit answers a thread as [post listing, comment listing].
        return {"_listings": payload}
    if not isinstance(payload, Mapping):
        raise _PlatformError("http_unavailable")
    return payload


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
    """Render a platform post as the markdown page it becomes."""
    lines = [f"# {title}"]
    if facts:
        lines.extend(("", facts))
    if link:
        lines.extend(("", f"Link: {link}"))
    if body:
        lines.extend(("", body))
    if comments:
        lines.extend(("", "## Comments", "", *comments))
    lines.extend(("", final_url))
    return HttpSuccess(
        requested_url=url,
        final_url=final_url,
        title=title,
        markdown="\n".join(lines).strip(),
        source=source,
    )


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _html_text(value: object) -> str:
    text = html.unescape(_TAG.sub(" ", strip_text(value)))
    return clip_line(one_line(text), MAX_COMMENT_CHARS)


def _date_unix(value: object) -> str:
    if not isinstance(value, (int, float)):
        return ""
    try:
        return datetime.fromtimestamp(float(value), tz=UTC).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return ""


def _count_fact(value: object, singular: str, plural: str) -> str:
    if not isinstance(value, int) or value < 0:
        return ""
    return f"{value} {singular if value == 1 else plural}"
