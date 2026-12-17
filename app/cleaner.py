import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Literal

from trafilatura import extract
from trafilatura.deduplication import LRUCache

from app.linkfilter import classify_link
from app.timing import elapsed_ms
from app.urls import is_valid_http_url

# A single article can run well past 20k characters; cutting there loses whole
# sections. Keep a generous per-page cap and let the caller's model budget own
# the final context limit.
MAX_MARKDOWN_CHARS = int(os.getenv("MAX_MARKDOWN_CHARS", "100000"))
MIN_MARKDOWN_CHARS = 200
MAX_CHROME_PAGE_CHARS = 1_000
MAX_CHROME_LINE_RATIO = 0.5
SHORT_LINE_CHARS = 40

CITATION_MARKER = re.compile(r"\\?\[\s*\\?\d+\\?\s*\\?\]")
# Trafilatura leaves footnote targets as bare parenthesised URLs.
CITATION_URL = re.compile(
    r"\s*\(\s*<?https?://[^()\s]*#(?:cite_note|cite_ref|endnote|_ftn)"
    r"[^()\s]*>?\s*\)"
)
SUP_TAG = re.compile(r"<sup\b[^>]*>.*?</sup>", re.IGNORECASE | re.DOTALL)
EDIT_MARKER = re.compile(r"\[edit\]", re.IGNORECASE)
BLANK_LINES = re.compile(r"\n{3,}")
MARKDOWN_LINK = re.compile(r"\[([^\[\]]*)\]\(\s*<?([^()\s<>]+)>?\s*\)")
INLINE_SPACE_RUN = re.compile(r"[ \t]{2,}")
SPACE_BEFORE_PUNCTUATION = re.compile(r"[ \t]+([.,;:!?)])")
FOOTNOTE_START = re.compile(r"^\s*\d+\.\s+(?:↑|Jump up to:)", re.MULTILINE)
MIN_CONTENT_BEFORE_REFERENCES = 200

ExtractionState = Literal["extracted", "empty"]
CleanErrorCode = Literal["invalid_input", "extraction_error"]

MESSAGES: dict[CleanErrorCode, str] = {
    "invalid_input": "Input must be HTML text and an absolute http(s) URL.",
    "extraction_error": "Content extraction failed.",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CleanSuccess:
    markdown_content: str
    extraction_state: ExtractionState
    source_html_bytes: int
    markdown_bytes: int


@dataclass(frozen=True, slots=True)
class CleanFailure:
    error_code: CleanErrorCode
    message: str


CleanOutcome = CleanSuccess | CleanFailure


def clean_to_markdown(raw_page_html: str, page_url: str) -> CleanOutcome:
    started_at = time.monotonic()
    clean_outcome = _clean(raw_page_html, page_url)
    duration_ms = elapsed_ms(started_at)
    if isinstance(clean_outcome, CleanSuccess):
        logger.info(
            "clean state=%s source_bytes=%d markdown_bytes=%d duration_ms=%d",
            clean_outcome.extraction_state,
            clean_outcome.source_html_bytes,
            clean_outcome.markdown_bytes,
            duration_ms,
        )
    else:
        logger.info(
            "clean state=failed error=%s duration_ms=%d",
            clean_outcome.error_code,
            duration_ms,
        )
    return clean_outcome


def _clean(raw_page_html: object, page_url: object) -> CleanOutcome:
    if not isinstance(raw_page_html, str) or not isinstance(page_url, str):
        return _failure("invalid_input")
    target_url = page_url.strip()
    if not is_valid_http_url(target_url):
        return _failure("invalid_input")
    try:
        source_html_bytes = len(raw_page_html.encode("utf-8"))
    except UnicodeEncodeError:
        return _failure("invalid_input")
    if not raw_page_html.strip():
        return CleanSuccess("", "empty", source_html_bytes, 0)
    try:
        extracted_markdown = extract(
            raw_page_html,
            url=target_url,
            output_format="markdown",
            include_comments=False,
            include_tables=False,
            include_links=True,
            include_images=False,
            include_formatting=True,
            favor_precision=True,
            deduplicate=LRUCache(),
            fast=False,
        )
    except Exception as exc:
        logger.warning("clean extraction error=%s", type(exc).__name__)
        return _failure("extraction_error")
    if extracted_markdown is None:
        markdown = ""
    else:
        markdown = _postprocess(extracted_markdown, target_url)
    if len(markdown) < MIN_MARKDOWN_CHARS or _is_chrome_only(markdown):
        return CleanSuccess("", "empty", source_html_bytes, 0)
    return CleanSuccess(
        markdown, "extracted", source_html_bytes, len(markdown.encode("utf-8"))
    )


def _is_chrome_only(markdown: str) -> bool:
    if len(markdown) >= MAX_CHROME_PAGE_CHARS:
        return False
    content_lines = [line for line in markdown.splitlines() if line.strip()]
    if not content_lines:
        return True
    short_line_count = sum(1 for line in content_lines if len(line) < SHORT_LINE_CHARS)
    return short_line_count / len(content_lines) > MAX_CHROME_LINE_RATIO


def _postprocess(raw_markdown: str, page_url: str) -> str:
    markdown = SUP_TAG.sub("", raw_markdown)
    markdown = CITATION_MARKER.sub("", markdown)
    markdown = CITATION_URL.sub("", markdown)
    markdown = EDIT_MARKER.sub("", markdown)
    markdown = _strip_references(markdown)
    markdown = _filter_links(markdown, page_url)
    markdown = "\n".join(line.rstrip() for line in markdown.splitlines())
    markdown = BLANK_LINES.sub("\n\n", markdown).strip()
    return _cap(markdown)


def _filter_links(markdown: str, page_url: str) -> str:
    seen_urls: set[str] = set()

    def replace_link(link_match: re.Match[str]) -> str:
        link_text = link_match.group(1)
        link_verdict = classify_link(link_text, link_match.group(2), page_url, seen_urls)
        if link_verdict == "keep":
            return link_match.group(0)
        if link_verdict == "drop":
            return ""
        return link_text

    filtered_markdown = MARKDOWN_LINK.sub(replace_link, markdown)
    filtered_markdown = INLINE_SPACE_RUN.sub(" ", filtered_markdown)
    return SPACE_BEFORE_PUNCTUATION.sub(r"\1", filtered_markdown)


def _strip_references(markdown: str) -> str:
    footnote_match = FOOTNOTE_START.search(markdown)
    if footnote_match is None or footnote_match.start() < MIN_CONTENT_BEFORE_REFERENCES:
        return markdown
    return markdown[: footnote_match.start()].rstrip()


def _cap(markdown: str) -> str:
    if len(markdown) <= MAX_MARKDOWN_CHARS:
        return markdown
    cut_index = markdown.rfind("\n\n", 0, MAX_MARKDOWN_CHARS)
    if cut_index < MAX_MARKDOWN_CHARS // 2:
        return markdown[:MAX_MARKDOWN_CHARS].rstrip()
    return markdown[:cut_index].rstrip()


def _failure(error_code: CleanErrorCode) -> CleanFailure:
    return CleanFailure(error_code, MESSAGES[error_code])
