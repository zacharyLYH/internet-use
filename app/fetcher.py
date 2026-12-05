import atexit
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from patchright.sync_api import (
    BrowserContext,
    Error,
    Page,
    Playwright,
    Request,
    Response,
    TimeoutError,
    sync_playwright,
)

from app.net import (
    HTML_CONTENT_TYPES,
    host_allowed,
    initial_error,
    url_allowed,
)
from app.timing import elapsed_ms
from app.urls import parse_http_url

ErrorCode = Literal[
    "invalid_url",
    "blocked_destination",
    "navigation_timeout",
    "network_error",
    "redirect_error",
    "unsupported_content_type",
    "response_too_large",
    "browser_unavailable",
]
WarningCode = Literal[
    "render_timeout",
    "possible_challenge",
    "empty_render",
    "resource_failures",
    "blocked_destination",
]
RenderState = Literal["complete", "partial"]
SettleResult = Literal["settled", "timeout", "too_large"]

MESSAGES: dict[ErrorCode, str] = {
    "invalid_url": "URL must be an absolute http(s) URL without credentials.",
    "blocked_destination": "Destination is not permitted.",
    "navigation_timeout": "Page did not become ready before the deadline.",
    "network_error": "Page could not be reached.",
    "redirect_error": "Page redirected incorrectly.",
    "unsupported_content_type": "Main document is not HTML.",
    "response_too_large": "Page HTML exceeds the configured limit.",
    "browser_unavailable": "Browser is unavailable.",
}


@dataclass(frozen=True, slots=True)
class PageSnapshot:
    requested_url: str
    final_url: str
    title: str
    status_code: int | None
    content_type: str | None
    raw_page_html: str
    render_state: RenderState
    warnings: tuple[WarningCode, ...] = ()


@dataclass(frozen=True, slots=True)
class FetchFailure:
    requested_url: str
    error_code: ErrorCode
    message: str
    warnings: tuple[WarningCode, ...] = ()


FetchOutcome = PageSnapshot | FetchFailure

PROFILE_DIR = Path(os.getenv("BROWSER_PROFILE_DIR", "data/browser-profile"))
MAX_HTML_CHARS = int(os.getenv("MAX_HTML_CHARS", "5000000"))
NAV_TIMEOUT_MS = int(os.getenv("NAV_TIMEOUT_MS", "30000"))
SETTLE_TIMEOUT_S = float(os.getenv("SETTLE_TIMEOUT_S", "8"))
TOTAL_TIMEOUT_S = float(os.getenv("TOTAL_TIMEOUT_S", "30"))
CHALLENGE_WAIT_S = float(os.getenv("CHALLENGE_WAIT_S", "5"))
# A wall shows a line or two of text; an article about one shows paragraphs.
CHALLENGE_TEXT_CHARS = 500

# Playwright's sync API is bound to the thread that started it, so launch, fetch,
# close, and stop all run on this one thread. The pool must outlive requests
# because shutdown goes through it.
_browser_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="browser")

_CHALLENGE_MARKERS = (
    "access denied",
    "are you a robot",
    "attention required",
    "captcha",
    "checking your browser",
    "enable javascript and cookies",
    "just a moment",
    "prove your humanity",
    "unusual traffic",
    "verify you are human",
    "verify your identity",
)
_SCRIPT_STYLE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL
)
logger = logging.getLogger(__name__)


class Browser:
    def __init__(
        self,
        profile_dir: Path = PROFILE_DIR,
        *,
        headless: bool = False,
        allow_private: bool = False,
        max_html_chars: int = MAX_HTML_CHARS,
        nav_timeout_ms: int = NAV_TIMEOUT_MS,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
        total_timeout_s: float = TOTAL_TIMEOUT_S,
        challenge_wait_s: float = CHALLENGE_WAIT_S,
    ) -> None:
        self._profile_dir = profile_dir
        self._headless = headless
        self._allow_private = allow_private
        self._max_html_chars = max_html_chars
        self._nav_timeout_ms = nav_timeout_ms
        self._settle_timeout_s = settle_timeout_s
        self._total_timeout_s = total_timeout_s
        self._challenge_wait_s = challenge_wait_s
        self._browser_context: BrowserContext | None = None
        self._allowed_hosts: dict[str, bool] = {}

    def fetch(
        self, url: str, *, total_timeout_s: float | None = None
    ) -> FetchOutcome:
        started_at = time.monotonic()
        time_budget_s = self._total_timeout_s
        if total_timeout_s is not None:
            time_budget_s = min(time_budget_s, total_timeout_s)
        return _browser_executor.submit(
            self._fetch_logged, url, started_at, time_budget_s
        ).result()

    def _fetch_logged(
        self, raw_url: str, started_at: float, time_budget_s: float
    ) -> FetchOutcome:
        fetch_outcome = self._fetch(raw_url, started_at, time_budget_s)
        hostname = (urlsplit(fetch_outcome.requested_url).hostname or "").lower()
        if isinstance(fetch_outcome, PageSnapshot):
            detail_text = (
                f"status={fetch_outcome.status_code}"
                f" render={fetch_outcome.render_state}"
            )
        else:
            detail_text = f"error={fetch_outcome.error_code}"
        logger.info(
            "fetch host=%s %s warnings=%s duration_ms=%d",
            hostname,
            detail_text,
            ",".join(fetch_outcome.warnings),
            elapsed_ms(started_at),
        )
        return fetch_outcome

    def _fetch(
        self, raw_url: str, started_at: float, time_budget_s: float
    ) -> FetchOutcome:
        """Runs on the browser thread, which owns the context, so no lock is needed."""
        requested_url = raw_url.strip()
        parsed_url = parse_http_url(requested_url)
        if parsed_url is None:
            return _failure(requested_url, "invalid_url")
        destination_error = initial_error(parsed_url, allow_private=self._allow_private)
        if destination_error is not None:
            return _failure(requested_url, destination_error)
        if time.monotonic() - started_at >= time_budget_s:
            # Spent its whole budget queued behind other browser work.
            return _failure(requested_url, "navigation_timeout")
        try:
            return self._fetch_page(requested_url, started_at, time_budget_s)
        except Error:
            self._close_context()
            return _failure(requested_url, "browser_unavailable")
        finally:
            self._allowed_hosts.clear()

    def close(self) -> None:
        """Close the context on the thread that owns Playwright."""
        try:
            _browser_executor.submit(self._close_context).result(timeout=5)
        except Exception:
            logger.debug("browser close failed", exc_info=True)

    def _fetch_page(
        self, requested_url: str, started_at: float, time_budget_s: float
    ) -> FetchOutcome:
        browser_context = self._ensure_context()
        page = browser_context.new_page()
        page_warnings: set[WarningCode] = set()
        main_document_blocked = False
        failed_resource_count = 0
        main_response: Response | None = None
        navigation_timed_out = False
        main_frame_id: str | None = None
        devtools_session = browser_context.new_cdp_session(page)

        def allow_or_fail_request(paused_request: dict[str, Any]) -> None:
            nonlocal main_document_blocked, main_frame_id
            intercepted_request_id = str(paused_request["requestId"])
            frame_id = str(paused_request.get("frameId", ""))
            is_document_request = paused_request.get("resourceType") == "Document"
            if is_document_request and main_frame_id is None:
                main_frame_id = frame_id
            target_url = urlsplit(str(paused_request["request"]["url"]))
            target_host = (target_url.hostname or "").lower()
            if target_url.scheme in ("http", "https") and target_host:
                host_is_allowed = host_allowed(
                    target_host,
                    allow_private=self._allow_private,
                    host_cache=self._allowed_hosts,
                )
            else:
                host_is_allowed = not is_document_request
            if host_is_allowed:
                devtools_session.send(
                    "Fetch.continueRequest", {"requestId": intercepted_request_id}
                )
                return
            if is_document_request and frame_id == main_frame_id:
                main_document_blocked = True
            page_warnings.add("blocked_destination")
            devtools_session.send(
                "Fetch.failRequest",
                {
                    "requestId": intercepted_request_id,
                    "errorReason": "BlockedByClient",
                },
            )

        def count_failed_request(failed_request: Request) -> None:
            nonlocal failed_resource_count
            failed_resource_count += 1

        def close_popup(popup_page: Page) -> None:
            try:
                popup_page.close()
            except Error:
                logger.debug("popup close failed", exc_info=True)

        devtools_session.on("Fetch.requestPaused", allow_or_fail_request)
        devtools_session.send(
            "Fetch.enable",
            {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]},
        )
        page.on("requestfailed", count_failed_request)
        page.on("popup", close_popup)
        try:
            try:
                main_response = page.goto(
                    requested_url,
                    wait_until="domcontentloaded",
                    timeout=_nav_timeout_ms(self._nav_timeout_ms, time_budget_s),
                )
            except TimeoutError:
                navigation_timed_out = True
            except Error as navigation_error:
                if main_document_blocked:
                    return _failure(requested_url, "blocked_destination")
                return _failure(requested_url, _nav_error_code(navigation_error))

            if main_document_blocked:
                return _failure(requested_url, "blocked_destination")
            if navigation_timed_out and page.url == "about:blank":
                return _failure(requested_url, "navigation_timeout")
            if not url_allowed(
                page.url,
                allow_private=self._allow_private,
                host_cache=self._allowed_hosts,
            ):
                return _failure(requested_url, "blocked_destination")

            document_content_type = _content_type(main_response)
            if document_content_type and document_content_type not in HTML_CONTENT_TYPES:
                return _failure(requested_url, "unsupported_content_type")

            settle_result = self._settle(page, started_at, time_budget_s)
            if settle_result == "too_large":
                return _failure(requested_url, "response_too_large")
            if navigation_timed_out or settle_result == "timeout":
                page_warnings.add("render_timeout")
            page_html = page.content()
            page_title = page.title()
            visible_text_chars = _text_length(page)
            is_interstitial = _is_thin(visible_text_chars) and _looks_like_challenge(
                page_title, page_html
            )
            if is_interstitial:
                self._wait_for_challenge(page, started_at, time_budget_s)
                page_html = page.content()
                page_title = page.title()
                visible_text_chars = _text_length(page)
            if visible_text_chars == 0:
                page_warnings.add("empty_render")
            if is_interstitial:
                page_warnings.add("possible_challenge")
            if failed_resource_count:
                page_warnings.add("resource_failures")
            rendered_fully = (
                not navigation_timed_out
                and settle_result == "settled"
                and visible_text_chars != 0
            )
            return PageSnapshot(
                requested_url=requested_url,
                final_url=page.url,
                title=page_title,
                status_code=main_response.status if main_response else None,
                content_type=document_content_type or None,
                raw_page_html=page_html,
                render_state="complete" if rendered_fully else "partial",
                warnings=tuple(sorted(page_warnings)),
            )
        finally:
            try:
                page.close()
            except Error:
                logger.debug("page close failed", exc_info=True)
            for stray_page in list(browser_context.pages):
                if stray_page is not page:
                    try:
                        stray_page.close()
                    except Error:
                        logger.debug("stray page close failed", exc_info=True)

    def _ensure_context(self) -> BrowserContext:
        if self._browser_context is not None:
            return self._browser_context
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        self._profile_dir.chmod(0o700)
        chrome_executable = os.getenv("CHROME_EXECUTABLE")
        launch_options: dict[str, Any] = {
            "headless": self._headless,
            "no_viewport": True,
        }
        if chrome_executable:
            launch_options["executable_path"] = chrome_executable
        else:
            launch_options["channel"] = "chrome"
        self._browser_context = _get_playwright().chromium.launch_persistent_context(
            str(self._profile_dir.resolve()),
            **launch_options,
        )
        return self._browser_context

    def _close_context(self) -> None:
        browser_context, self._browser_context = self._browser_context, None
        if browser_context is not None:
            try:
                browser_context.close()
            except Error:
                logger.debug("browser context close failed", exc_info=True)

    def _wait_for_challenge(
        self, page: Page, started_at: float, time_budget_s: float
    ) -> None:
        """Give interstitials a chance to clear before extracting."""
        if self._challenge_wait_s <= 0:
            return
        give_up_at = min(
            started_at + time_budget_s,
            time.monotonic() + self._challenge_wait_s,
        )
        while time.monotonic() < give_up_at:
            time.sleep(0.5)
            try:
                if not _looks_like_challenge(page.title(), page.content()):
                    return
            except Error:
                logger.debug("challenge check failed", exc_info=True)
                return

    def _settle(
        self, page: Page, started_at: float, time_budget_s: float
    ) -> SettleResult:
        """Poll the DOM until it stops changing, it grows too large, or time runs out."""
        give_up_at = min(
            started_at + time_budget_s, time.monotonic() + self._settle_timeout_s
        )
        previous_fingerprint: tuple[str, int | None, str] | None = None
        stable_samples = 0
        while time.monotonic() < give_up_at:
            try:
                html_length = _html_length(page)
                current_fingerprint = (page.url, html_length, page.title())
            except Error:
                return "timeout"
            if html_length is not None and html_length > self._max_html_chars:
                return "too_large"
            # An unreadable DOM is never stable: settling needs a real measurement.
            if html_length is not None and current_fingerprint == previous_fingerprint:
                stable_samples += 1
                if stable_samples >= 2:
                    return "settled"
            else:
                previous_fingerprint, stable_samples = current_fingerprint, 0
            time.sleep(0.25)
        return "timeout"


def _failure(requested_url: str, error_code: ErrorCode) -> FetchFailure:
    return FetchFailure(requested_url, error_code, MESSAGES[error_code])


def _nav_error_code(navigation_error: Error) -> ErrorCode:
    if "ERR_TOO_MANY_REDIRECTS" in str(navigation_error).upper():
        return "redirect_error"
    return "network_error"


def _nav_timeout_ms(configured_nav_timeout_ms: int, time_budget_s: float) -> int:
    return max(1, min(configured_nav_timeout_ms, int(time_budget_s * 1000)))


def _content_type(main_response: Response | None) -> str:
    if main_response is None:
        return ""
    return (main_response.headers.get("content-type") or "").split(";")[0].strip().lower()


def _html_length(page: Page) -> int | None:
    """Serialized size of the live DOM, or None when the page cannot be read."""
    try:
        return int(page.evaluate("document.documentElement.outerHTML.length"))
    except (Error, ValueError):
        logger.debug("dom length unavailable", exc_info=True)
        return None


def _text_length(page: Page) -> int | None:
    """Visible text length, or None when the page cannot be read."""
    script = "document.body ? document.body.innerText.trim().length : 0"
    try:
        return int(page.evaluate(script))
    except (Error, ValueError):
        logger.debug("visible text length unavailable", exc_info=True)
        return None


def _looks_like_challenge(page_title: str, page_html: str) -> bool:
    """Only the rendered document counts; script and style bodies are ignored."""
    visible_html = _SCRIPT_STYLE.sub(" ", page_html[:20000])
    haystack = f"{page_title}\n{visible_html[:5000]}".lower()
    return any(marker in haystack for marker in _CHALLENGE_MARKERS)


def _is_thin(visible_text_chars: int | None) -> bool:
    """True when the page has too little text to be anything but a wall.

    A wall shows a line or two; an article *about* CAPTCHAs shows paragraphs.
    """
    return visible_text_chars is None or visible_text_chars < CHALLENGE_TEXT_CHARS


_playwright_driver_lock = threading.Lock()
_playwright_driver: Playwright | None = None


def _get_playwright() -> Playwright:
    global _playwright_driver
    with _playwright_driver_lock:
        if _playwright_driver is None:
            _playwright_driver = sync_playwright().start()
        return _playwright_driver


def _stop_playwright() -> None:
    global _playwright_driver
    with _playwright_driver_lock:
        stopped_driver, _playwright_driver = _playwright_driver, None
    if stopped_driver is not None:
        try:
            stopped_driver.stop()
        except Exception:
            logger.debug("playwright stop failed", exc_info=True)


_browser = Browser()


def shutdown_fetcher() -> None:
    """Close the browser and stop Playwright on the thread that owns them."""
    try:
        _browser.close()
    except Exception:
        logger.debug("browser shutdown failed", exc_info=True)
    try:
        _browser_executor.submit(_stop_playwright).result(timeout=5)
    except Exception:
        logger.debug("playwright shutdown failed", exc_info=True)


atexit.register(shutdown_fetcher)


def fetch_target_page(
    url: str, *, total_timeout_s: float | None = None
) -> FetchOutcome:
    return _browser.fetch(url, total_timeout_s=total_timeout_s)
