import re
from collections.abc import Iterable
from urllib.parse import SplitResult, urlsplit, urlunsplit

_URL_IN_TEXT = re.compile(r"https?://[^\s<>()\[\]{}\"']+", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".,;:!?'\""
_WRAPPERS = {"<": ">", "(": ")", "[": "]"}
_CLOSERS = {")": "(", "]": "["}


def parse_http_url(url: str) -> SplitResult | None:
    try:
        parsed_url = urlsplit(url)
        _ = parsed_url.port
    except ValueError:
        return None
    if (
        parsed_url.scheme not in ("http", "https")
        or not parsed_url.hostname
        or parsed_url.username
        or parsed_url.password
    ):
        return None
    return parsed_url


def is_valid_http_url(url: str) -> bool:
    return parse_http_url(url) is not None


def parse_lenient_url(url: str) -> SplitResult | None:
    """Parse a URL that may carry markdown or model decorations."""
    candidate = url.strip()
    while True:
        stripped = candidate.rstrip(_TRAILING_PUNCTUATION)
        opening = stripped[:1]
        if opening in _WRAPPERS and stripped.endswith(_WRAPPERS[opening]):
            stripped = stripped[1:-1].strip()
        if stripped == candidate:
            break
        candidate = stripped
    while (
        candidate[-1:] in _CLOSERS
        and candidate.count(_CLOSERS[candidate[-1]]) < candidate.count(candidate[-1])
    ):
        candidate = candidate[:-1].rstrip(_TRAILING_PUNCTUATION)
    return parse_http_url(candidate)


def extract_urls(text: str) -> tuple[list[str], str]:
    """Pull every http(s) URL out of free text.

    Returns ``(urls, remaining_text)``: the URLs in first-seen order (invalid
    candidates ignored, duplicates dropped by canonical key) and the leftover
    text with the URLs removed and whitespace collapsed. Used to split a message
    like ``"compare https://a.com and https://b.com"`` into direct fetch
    targets plus the query that still goes to search.
    """
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_IN_TEXT.finditer(text):
        candidate = match.group(0).rstrip(_TRAILING_PUNCTUATION)
        parsed_url = parse_http_url(candidate)
        if parsed_url is None:
            continue
        key = canonical_url(parsed_url)
        if key in seen:
            continue
        seen.add(key)
        urls.append(parsed_url.geturl())
    if not urls:
        return [], text.strip()
    remaining = re.sub(r"\s{2,}", " ", _URL_IN_TEXT.sub(" ", text)).strip()
    return urls, remaining


def url_key(url: str) -> str | None:
    """Canonical comparison key for a URL, or None when it cannot be parsed."""
    parsed_url = parse_lenient_url(url)
    if parsed_url is None:
        return None
    return canonical_url(parsed_url)


def canonical_url(parsed_url: SplitResult) -> str:
    """Stable key for dedupe and matching: lowercase scheme/host, no trailing
    slash, no fragment."""
    return urlunsplit(
        (
            parsed_url.scheme.lower(),
            parsed_url.netloc.lower(),
            parsed_url.path.rstrip("/"),
            parsed_url.query,
            "",
        )
    )


def host_matches(host: str, domains: Iterable[str]) -> bool:
    """True when host equals one of the domains or is a subdomain of one."""
    lowered_host = host.lower()
    return any(
        lowered_host == known_domain or lowered_host.endswith(f".{known_domain}")
        for known_domain in domains
    )
