from uuid import uuid4

from app.cleaner import CleanSuccess
from app.fetcher import PageSnapshot
from app.httpfetch import HttpFailure, HttpSuccess
from app.media import MediaFailure, MediaMetadata, MediaSuccess
from app.pipeline import (
    CleanPage,
    ExtractRequest,
    FetchBatch,
    FetchPage,
    Finish,
    HttpText,
    OrchestratorConfig,
    TranscribeMedia,
    Transition,
    build_response,
    clean_finished,
    http_finished,
    media_finished,
    next_page_action,
    start_pipeline,
)

X_URL = "https://x.com/someone/status/123"
YOUTUBE_URL = "https://www.youtube.com/watch?v=abc"
ARTICLE_URL = "https://example.com/post"


def _config(**overrides: object) -> OrchestratorConfig:
    values: dict[str, object] = {
        "page_delay_min_s": 0.0,
        "page_delay_max_s": 0.0,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)  # type: ignore[arg-type]


def _snapshot(url: str) -> PageSnapshot:
    return PageSnapshot(
        requested_url=url,
        final_url=url,
        title="Post",
        status_code=200,
        content_type="text/html",
        raw_page_html="<html><body><p>rendered</p></body></html>",
        render_state="complete",
    )


def _http_ok(url: str, markdown: str) -> HttpSuccess:
    return HttpSuccess(
        requested_url=url,
        final_url=url,
        title="Title",
        markdown=markdown,
        source="http",
    )


def _media_ok(url: str) -> MediaSuccess:
    return MediaSuccess(
        metadata=MediaMetadata(
            requested_url=url,
            final_url=url,
            title="Clip",
            description="A description",
            duration_s=42,
            uploader="Uploader",
            platform="Twitter",
        ),
        transcript="spoken words",
        transcript_source="stt",
        transcript_state="extracted",
    )


def _page_action(transition: Transition) -> HttpText | TranscribeMedia | FetchPage:
    """A URL request is a batch of one; expand it to the first page's action."""
    assert isinstance(transition.action, FetchBatch)
    target = transition.action.targets[0]
    return next_page_action(transition.state, target.url, target.ordinal)


def test_every_text_page_starts_with_plain_http() -> None:
    for url in (ARTICLE_URL, X_URL):
        transition = start_pipeline(
            uuid4(), ExtractRequest(url=url), _config(stt_enabled=True)
        )
        page_action = _page_action(transition)
        assert isinstance(page_action, HttpText)
        assert page_action.url == url


def test_media_only_hosts_still_go_straight_to_yt_dlp() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=YOUTUBE_URL), _config(stt_enabled=True)
    )

    page_action = _page_action(transition)
    assert isinstance(page_action, TranscribeMedia)
    assert page_action.text_page is None


def test_media_only_hosts_scrape_when_stt_is_off() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=YOUTUBE_URL), _config(stt_enabled=False)
    )

    assert isinstance(_page_action(transition), FetchPage)


def test_http_can_be_disabled() -> None:
    transition = start_pipeline(
        uuid4(),
        ExtractRequest(url=ARTICLE_URL),
        _config(http_text_enabled=False),
    )

    assert isinstance(_page_action(transition), FetchPage)


def test_long_text_wins_over_transcription() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )

    finished = http_finished(
        transition.state,
        HttpText(X_URL, 1),
        _http_ok(X_URL, "x" * 1000),
    )

    assert isinstance(finished.action, Finish)
    page = finished.state.pages[0]
    assert page.extraction_state == "extracted"
    assert page.media is None


def test_thin_text_on_a_media_capable_host_tries_transcription() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )

    finished = http_finished(
        transition.state,
        HttpText(X_URL, 1),
        _http_ok(X_URL, "short caption"),
    )

    assert isinstance(finished.action, TranscribeMedia)
    assert finished.action.text_page is not None
    assert finished.action.text_page.markdown == "short caption"
    assert finished.state.pages == ()


def test_thin_text_on_a_plain_article_is_kept() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=ARTICLE_URL), _config(stt_enabled=True)
    )

    finished = http_finished(
        transition.state,
        HttpText(ARTICLE_URL, 1),
        _http_ok(ARTICLE_URL, "short note"),
    )

    assert isinstance(finished.action, Finish)
    assert finished.state.pages[0].markdown == "short note"


def test_http_failure_falls_back_to_media_on_media_capable_hosts() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )

    finished = http_finished(
        transition.state,
        HttpText(X_URL, 1),
        HttpFailure(X_URL, "http_blocked", "refused"),
    )

    assert isinstance(finished.action, TranscribeMedia)
    assert finished.action.text_page is None
    assert [event.event_type for event in finished.events] == ["http.failed"]


def test_http_failure_falls_back_to_the_browser() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=ARTICLE_URL), _config(stt_enabled=True)
    )

    finished = http_finished(
        transition.state,
        HttpText(ARTICLE_URL, 1),
        HttpFailure(ARTICLE_URL, "http_blocked", "refused"),
    )

    assert isinstance(finished.action, FetchPage)
    assert finished.action.url == ARTICLE_URL


def test_media_success_after_thin_text_wins() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )
    text_page = http_finished(
        transition.state,
        HttpText(X_URL, 1),
        _http_ok(X_URL, "short caption"),
    ).state.pages

    assert text_page == ()
    finished = media_finished(
        transition.state,
        TranscribeMedia(X_URL, 1, text_page=None),
        _media_ok(X_URL),
    )

    page = finished.state.pages[0]
    assert page.media is not None
    assert page.media.transcript_state == "extracted"
    assert "spoken words" in page.markdown


def test_media_failure_keeps_the_thin_text() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )
    thin = http_finished(
        transition.state,
        HttpText(X_URL, 1),
        _http_ok(X_URL, "short caption"),
    )
    assert isinstance(thin.action, TranscribeMedia)

    finished = media_finished(
        transition.state,
        thin.action,
        MediaFailure(X_URL, "media_unavailable", "No video could be found."),
    )

    page = finished.state.pages[0]
    assert page.extraction_state == "extracted"
    assert page.markdown == "short caption"
    assert page.media is None


def test_media_failure_on_a_text_host_falls_back_to_the_browser() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )

    finished = media_finished(
        transition.state,
        TranscribeMedia(X_URL, 1),
        MediaFailure(X_URL, "media_unavailable", "gone"),
    )

    assert isinstance(finished.action, FetchPage)
    assert finished.action.url == X_URL
    assert finished.state.pages == ()


def test_media_failure_on_a_media_only_host_is_reported() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=YOUTUBE_URL), _config(stt_enabled=True)
    )

    finished = media_finished(
        transition.state,
        TranscribeMedia(YOUTUBE_URL, 1),
        MediaFailure(YOUTUBE_URL, "media_unavailable", "gone"),
    )

    page = finished.state.pages[0]
    assert page.extraction_state == "failed"
    assert page.error is not None
    assert page.error.code == "media_unavailable"
    assert build_response(finished.state).outcome == "completed_with_errors"


def test_browser_page_finishes_without_a_second_media_attempt() -> None:
    transition = start_pipeline(
        uuid4(), ExtractRequest(url=X_URL), _config(stt_enabled=True)
    )

    finished = clean_finished(
        transition.state,
        CleanPage(_snapshot(X_URL), 1),
        CleanSuccess("", "empty", 120, 0),
    )

    assert isinstance(finished.action, Finish)
    assert finished.state.pages[0].extraction_state == "empty"


def test_request_started_records_the_url_and_query() -> None:
    by_url = start_pipeline(uuid4(), ExtractRequest(url=X_URL))
    by_query = start_pipeline(uuid4(), ExtractRequest(query="how do heat pumps work"))

    assert by_url.events[0].details["url"] == X_URL
    assert by_query.events[0].details["query"] == "how do heat pumps work"
