from collections.abc import Iterable
from urllib.parse import SplitResult, urlsplit, urlunsplit

_TRAILING_PUNCTUATION = ".,;:!?)]}'\""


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
    return parse_http_url(url.strip().strip("<>").rstrip(_TRAILING_PUNCTUATION))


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
