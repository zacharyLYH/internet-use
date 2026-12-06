"""Deterministic link triage shared by search normalization and extraction.

No model calls: cheap rules decide whether a URL is obviously low value and what
to do with an inline article link. Noisy links are unwrapped rather than
deleted, so extracted prose stays intact.
"""

import re
from typing import Literal
from urllib.parse import SplitResult

from app.urls import (
    canonical_url,
    host_matches,
    parse_http_url,
    parse_lenient_url,
    url_key,
)

LinkVerdict = Literal["keep", "unwrap", "drop"]

NOISY_HOSTS = frozenset(
    {
        "accounts.google.com",
        "challenges.cloudflare.com",
        "consent.google.com",
        "consent.yahoo.com",
        "guce.yahoo.com",

        "adform.net",
        "adnxs.com",
        "adroll.com",
        "adservice.google.com",
        "amazon-adsystem.com",
        "anrdoezrs.net",
        "awin1.com",
        "clickbank.net",
        "criteo.com",
        "doubleclick.net",
        "dpbolvw.net",
        "googleadservices.com",
        "googlesyndication.com",
        "jdoqocy.com",
        "kqzyfj.com",
        "linksynergy.com",
        "media.net",
        "mgid.com",
        "outbrain.com",
        "popads.net",
        "propellerads.com",
        "quantserve.com",
        "revcontent.com",
        "scorecardresearch.com",
        "shareasale.com",
        "skimresources.com",
        "taboola.com",
        "tkqlhce.com",
        "viglink.com",

        "amplitude.com",
        "google-analytics.com",
        "googletagmanager.com",
        "hotjar.com",
        "mixpanel.com",
        "newrelic.com",
        "segment.io",
        "sentry.io",

        "bit.ly",
        "buff.ly",
        "cutt.ly",
        "goo.gl",
        "is.gd",
        "lnk.to",
        "ow.ly",
        "rb.gy",
        "rebrand.ly",
        "shorturl.at",
        "t.co",
        "t.ly",
        "tiny.cc",
        "tinyurl.com",
        "v.gd",

        "12ft.io",
        "translate.google.com",
        "translate.goog",
        "webcache.googleusercontent.com",

        "4shared.com",
        "mediafire.com",
        "mega.nz",
        "rapidgator.net",
        "uploaded.net",
        "uploadhaven.com",
        "zippyshare.com",
    }
)

# Matched against individual path segments, so all entries stay lowercase.
NOISY_PATH_SEGMENTS = frozenset(
    """
    login log-in logout log-out signin sign-in signout signup sign-up
    register account accounts profile settings preferences cart checkout
    basket subscribe subscription newsletter unsubscribe privacy
    privacy-policy terms terms-of-service tos legal imprint cookies
    cookie-policy consent contact support help faq search tag tags
    category categories read-more share aclk adclick adserver rss feed
    sitemap wp-login.php wp-admin
    """.split()
)
AUTH_TITLE = re.compile(
    r"^(?:sign[ -]?in|log[ -]?in|login|create account|register|verify your identity)(?:\b|\s*[-|:])",
    re.IGNORECASE,
)
AUTH_SNIPPET = re.compile(
    r"^(?:please )?(?:sign[ -]?in|log[ -]?in|login) to (?:continue|view|access)\b",
    re.IGNORECASE,
)
QUERY_STOP_WORDS = frozenset(
    """
    a an the
    and or but nor so yet as if then than that this these those
    at by for from in into of on to with about above across after against
    along among around before behind below beneath beside between beyond
    during except inside near off onto out over past since through toward
    under until up upon via within without per vs versus
    am is are was were be been being
    i me my mine myself we us our ours ourselves
    you your yours yourself yourselves
    he him his she her hers it its they them their theirs
    who whom whose what which
    can could would should will shall may might must do does did
    have has had having
    please kindly pls plz thanks thank thankyou
    hi hello hey dear regards cheers sorry pardon excuse
    want wants wanted need needs needed like liked wish hope
    """.split()
)
# Long enough to keep distinct words apart, short enough to join inflections.
STEM_CHARS = 6


def strip_query_filler(query: str) -> str:
    """Drop filler words (articles, conjunctions, pronouns, niceties) from a query.

    Cutting a URL out of a message leaves scaffolding like ``"please find my
    report thanks"``; search engines ignore these, so remove filler tokens and
    collapse the rest. Only applied to the leftover of a URL split, never to a
    query the caller typed in full, so natural phrases are left intact.
    """
    kept = [
        token
        for token in query.split()
        if _unpunctuated(token) not in QUERY_STOP_WORDS
    ]
    return " ".join(kept).strip()


def _unpunctuated(token: str) -> str:
    return token.strip(".,;:!?'\"").lower()


def low_value_result_reason(
    url: str, title: str = "", snippet: str = "", query: str = ""
) -> str | None:
    """Why a search result is obviously not worth fetching, or None to keep it."""
    parsed = parse_http_url(url)
    if parsed is None or _is_noisy_target(parsed, page_key=None):
        return "low_value_url"
    normalized_title = " ".join(title.lower().split()).strip(" -|:")
    normalized_snippet = " ".join(snippet.split())
    if AUTH_TITLE.match(normalized_title) or AUTH_SNIPPET.match(normalized_snippet):
        return "auth_or_account_page"
    query_keywords = _content_terms(query) - QUERY_STOP_WORDS
    if len(query_keywords) > 1:
        result_keywords = _content_terms(f"{title} {snippet}")
        if not _stems(query_keywords) & _stems(result_keywords):
            return "query_term_mismatch"
    return None


def _content_terms(raw_text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", raw_text.lower())
        if len(word) > 1 and (not word.isdigit() or len(word) > 2)
    }


def _stems(content_terms: set[str]) -> set[str]:
    """Crude stems, so ``transformers`` still matches ``transformer``."""
    return {
        (term[:-1] if len(term) > 3 and term.endswith("s") else term)[:STEM_CHARS]
        for term in content_terms
    }


def classify_link(
    link_text: str, target_url: str, page_url: str, seen_urls: set[str]
) -> LinkVerdict:
    """Decide what to do with one inline link found in extracted content.

    Useful targets keep the link. Noisy targets keep their text but lose the
    href, so the surrounding sentence still reads normally. Only links with no
    visible text are removed outright.
    """
    if not " ".join(link_text.split()).strip():
        return "drop"
    parsed_target = parse_lenient_url(target_url)
    if parsed_target is None:
        return "unwrap"
    target_key = canonical_url(parsed_target)
    if target_key in seen_urls or _is_noisy_target(parsed_target, page_key=url_key(page_url)):
        return "unwrap"
    seen_urls.add(target_key)
    return "keep"


def _is_noisy_target(parsed_target: SplitResult, *, page_key: str | None) -> bool:
    hostname = (parsed_target.hostname or "").lower()
    if not hostname or host_matches(hostname, NOISY_HOSTS):
        return True
    if page_key is not None and canonical_url(parsed_target) == page_key:
        return True
    path_segments = [
        path_segment
        for path_segment in parsed_target.path.lower().split("/")
        if path_segment
    ]
    if not path_segments:
        return True
    return any(path_segment in NOISY_PATH_SEGMENTS for path_segment in path_segments)
