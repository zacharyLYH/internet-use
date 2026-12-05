import threading
from pathlib import Path

import pytest

import app.fetcher as fetcher_module
from app.fetcher import Browser, FetchFailure, FetchOutcome, shutdown_fetcher


@pytest.mark.parametrize(
    "url",
    [
        "",
        "example.com",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://user:pass@example.com",
        "http://example.com:99999",
    ],
)
def test_invalid_urls(url: str) -> None:
    outcome = fetcher_module.fetch_target_page(url)

    assert isinstance(outcome, FetchFailure)
    assert outcome.error_code == "invalid_url"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://10.0.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_private_and_metadata_destinations_are_blocked(url: str) -> None:
    outcome = fetcher_module.fetch_target_page(url)

    assert isinstance(outcome, FetchFailure)
    assert outcome.error_code == "blocked_destination"


def test_browser_work_stays_on_one_dedicated_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Playwright is thread-bound, so every call must run on one thread."""
    threads: list[str] = []

    def fake_fetch(
        self: Browser, url: str, started: float, total_timeout_s: float
    ) -> FetchOutcome:
        threads.append(threading.current_thread().name)
        return FetchFailure(url, "network_error", "stub")

    def fake_close_context(self: Browser) -> None:
        threads.append(threading.current_thread().name)

    monkeypatch.setattr(Browser, "_fetch", fake_fetch)
    monkeypatch.setattr(Browser, "_close_context", fake_close_context)
    browser = Browser(profile_dir=tmp_path / "profile")

    def fetch_then_close() -> None:
        browser.fetch("https://example.com/a", total_timeout_s=1.0)
        browser.close()

    worker = threading.Thread(target=fetch_then_close, name="pipeline-worker-1")
    worker.start()
    worker.join(timeout=5)
    browser.fetch("https://example.com/b", total_timeout_s=1.0)

    assert threads == [threads[0]] * 3
    assert threads[0] not in {"pipeline-worker-1", threading.current_thread().name}


def test_shutdown_fetcher_stops_playwright_on_the_browser_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: list[str] = []

    monkeypatch.setattr(
        fetcher_module, "_browser", Browser(profile_dir=tmp_path / "profile")
    )
    monkeypatch.setattr(
        Browser,
        "_close_context",
        lambda self: threads.append(threading.current_thread().name),
    )
    monkeypatch.setattr(
        fetcher_module,
        "_stop_playwright",
        lambda: threads.append(threading.current_thread().name),
    )

    shutdown_fetcher()

    assert len(threads) == 2
    assert threads[0] == threads[1]
    assert threads[0] != threading.current_thread().name
