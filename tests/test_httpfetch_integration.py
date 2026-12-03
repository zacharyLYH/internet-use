"""Live checks against real sites, including the X URL from the running logs.

Skipped unless RUN_LIVE_TESTS=1, because they depend on the network and on the
sites not blocking the runner. Run them with:

    RUN_LIVE_TESTS=1 .venv/bin/pytest -q tests/test_httpfetch_integration.py
"""

import os
from pathlib import Path
from uuid import uuid4

import pytest

from app.httpfetch import HttpSuccess, extract_http_text
from app.orchestrator import Orchestrator
from app.pipeline import ExtractRequest, OrchestratorConfig
from app.tracer import close_tracer, init_tracer
from tests.test_utils import read_trace_events, remove_sqlite_database

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="set RUN_LIVE_TESTS=1 to hit live sites",
)

# The URL pasted into the app that returned no content (see traces.sqlite3).
X_URL = "https://x.com/majmudaradam/status/2127683064730108036?a=aZ_4"
X_EXCERPT = "agents will be better than humans at every single skill"
REDDIT_URL = (
    "https://www.reddit.com/r/Python/comments/yqrr94/"
    "python_asyncio_the_complete_guide/"
)
HN_URL = "https://news.ycombinator.com/item?id=8863"


def _config() -> OrchestratorConfig:
    return OrchestratorConfig(
        fetch_timeout_s=30.0,
        http_timeout_s=20.0,
        media_timeout_s=60.0,
        page_delay_min_s=0.0,
        page_delay_max_s=0.0,
    )


def _run(tmp_path: Path, url: str) -> tuple[dict[str, object], list[str]]:
    db_path = tmp_path / "traces.sqlite3"
    close_tracer()
    init_tracer(db_path)
    try:
        response = Orchestrator(_config()).run(uuid4(), ExtractRequest(url=url))
        events = [
            event_type
            for event_type, _ in read_trace_events(db_path, response.request_id)
        ]
    finally:
        close_tracer()
        remove_sqlite_database(db_path)
    return response.model_dump(), events


def test_live_x_thread_is_read_with_plain_http() -> None:
    outcome = extract_http_text(X_URL, timeout_s=20.0)

    assert isinstance(outcome, HttpSuccess)
    assert outcome.source == "http"
    assert len(outcome.markdown) > 1000
    assert X_EXCERPT in outcome.markdown


def test_live_x_url_through_the_pipeline(tmp_path: Path) -> None:
    body, events = _run(tmp_path, X_URL)
    page = body["pages"][0]  # type: ignore[index]

    assert body["outcome"] == "completed"
    assert page["extraction_state"] == "extracted"
    assert X_EXCERPT in page["markdown"]
    assert "http.completed" in events
    # Long text wins: no browser and no yt-dlp for a text thread.
    assert "fetch.started" not in events
    assert "media.started" not in events


def test_live_hacker_news_thread_through_the_pipeline(tmp_path: Path) -> None:
    body, events = _run(tmp_path, HN_URL)
    page = body["pages"][0]  # type: ignore[index]

    assert page["extraction_state"] == "extracted"
    assert "## Comments" in page["markdown"]
    assert "http.completed" in events


def test_live_reddit_never_reports_a_media_error(tmp_path: Path) -> None:
    body, events = _run(tmp_path, REDDIT_URL)
    page = body["pages"][0]  # type: ignore[index]

    # Reddit may block the runner; what must never happen is the old behaviour
    # of reporting a media error for a text thread.
    error = page["error"] or {}
    assert error.get("code") != "media_unavailable"
    assert events[0] == "request.started"
    assert "http.started" in events
