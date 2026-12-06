from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import app.stt as stt
from app.fetcher import PageSnapshot
from app.main import AppSettings, create_app
from app.pipeline import OrchestratorConfig
from tests.test_utils import EMPTY_HTML, page_snapshot

API_KEY = "test-api-key"


def settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    keys_file = tmp_path / "api_keys.txt"
    keys_file.write_text(f"{API_KEY}\n", encoding="utf-8")
    keys_file.chmod(0o600)
    values: dict[str, Any] = {
        "trace_db_path": tmp_path / "traces.sqlite3",
        "api_keys_file": keys_file,
        "queue_max_size": 4,
        "queue_wait_s": 10.0,
    }
    values.update(overrides)
    return AppSettings(**values)


def config() -> OrchestratorConfig:
    return OrchestratorConfig(
        page_delay_min_s=0.0,
        page_delay_max_s=0.0,
        stt_enabled=False,
        http_text_enabled=False,
    )


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(settings(tmp_path), config())) as test_client:
        yield test_client


def headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"}


def configure_stt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stt, "STT_BASE_URL", "https://stt.test/v1")
    monkeypatch.setattr(stt, "STT_API_KEY", "test-key")
    monkeypatch.setattr(stt, "STT_MODEL", "whisper-1")


def test_chat_requires_auth(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "test"}]},
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_chat_requires_a_text_message(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        headers=headers(),
        json={"messages": [{"role": "user", "content": ""}]},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_chat_scrapes_a_direct_url(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_fetch(
        url: str, *, total_timeout_s: float | None = None
    ) -> PageSnapshot:
        calls.append(url)
        return page_snapshot(url)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = client.post(
        "/v1/chat/completions",
        headers=headers(),
        json={
            "messages": [
                {"role": "user", "content": "https://example.com/article"}
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert "Article title" in body["choices"][0]["message"]["content"]
    assert calls == ["https://example.com/article"]


def test_transcriptions_require_auth(client: TestClient) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
    )

    assert response.status_code == 401


def test_transcriptions_unconfigured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stt, "STT_API_KEY", "")

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "stt_not_configured"


def test_transcriptions_forward_the_upload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)
    calls: list[tuple[str, bytes, float, str | None]] = []

    def fake_transcribe(
        path: Path, *, timeout_s: float, language_hint: str | None = None
    ) -> stt.TranscriptionOutcome:
        calls.append((path.name, path.read_bytes(), timeout_s, language_hint))
        return stt.TranscriptionSuccess("hello")

    monkeypatch.setattr(stt, "transcribe_audio", fake_transcribe)

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"audio-bytes", "audio/mpeg")},
        data={"model": "ignored", "language": "fr"},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello"}
    assert calls == [("upload.mp3", b"audio-bytes", 300.0, "fr")]


def test_transcriptions_reject_unsupported_response_format(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
        data={"response_format": "text"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_transcriptions_map_upstream_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)
    monkeypatch.setattr(
        stt,
        "transcribe_audio",
        lambda *args, **kwargs: stt.TranscriptionFailure(
            "stt_request_failed", "boom"
        ),
    )

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_stt_failed"


def test_transcriptions_return_empty_text_for_silence(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)
    monkeypatch.setattr(
        stt,
        "transcribe_audio",
        lambda *args, **kwargs: stt.TranscriptionFailure(
            "stt_empty_transcript", "transcript was empty"
        ),
    )

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"audio", "audio/mpeg")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": ""}


def test_transcriptions_reject_empty_upload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)

    response = client.post(
        "/v1/audio/transcriptions",
        headers=headers(),
        files={"file": ("clip.mp3", b"", "audio/mpeg")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_transcriptions_reject_oversized_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_stt(monkeypatch)
    app = create_app(settings(tmp_path, max_audio_bytes=4), config())

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            headers=headers(),
            files={"file": ("clip.mp3", b"audio-bytes", "audio/mpeg")},
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_unreadable_content_length_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        content=b'{"messages": [{"role": "user", "content": "hi"}]}',
        headers={
            **headers(),
            "Content-Type": "application/json",
            "Content-Length": "not-a-number",
        },
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def chat(
    client: TestClient, content: str, **extra: Any
) -> Any:
    payload: dict[str, Any] = {
        "model": "caller-model",
        "messages": [{"role": "user", "content": content}],
    }
    payload.update(extra)
    return client.post("/v1/chat/completions", headers=headers(), json=payload)


def test_chat_returns_the_openai_envelope(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    response = chat(client, "https://example.com/article")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
    }
    assert body["object"] == "chat.completion"
    assert body["id"] == (
        "chatcmpl-" + response.headers["x-request-id"].replace("-", "")
    )
    assert body["model"] == "caller-model"
    assert isinstance(body["created"], int)
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    assert "Article title" in choice["message"]["content"]
    assert body["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def test_chat_defaults_the_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url),
    )

    response = client.post(
        "/v1/chat/completions",
        headers=headers(),
        json={
            "messages": [
                {"role": "user", "content": "https://example.com/article"}
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["model"] == "internet-use"


def test_chat_empty_extraction_is_an_empty_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.orchestrator.fetch_target_page",
        lambda url, *, total_timeout_s=None: page_snapshot(url, EMPTY_HTML),
    )

    response = chat(client, "https://example.com/empty")

    assert response.status_code == 200
    body = response.json()
    assert body["choices"][0]["message"]["content"] == ""
    assert body["choices"][0]["finish_reason"] == "stop"


def test_chat_joins_pages_in_fetch_order(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        {
            "title": "First",
            "url": "https://example.com/first",
            "content": "first",
        },
        {
            "title": "Second",
            "url": "https://example.com/second",
            "content": "second",
        },
    ]
    monkeypatch.setattr(
        "app.orchestrator.fetch_search_response",
        lambda query, *, pageno=1, timeout_s=0.0: {"results": hits},
    )

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> Any:
        marker = "First" if url.endswith("first") else "Second"
        html = (
            f"<html><head><title>{marker}</title></head><body><article>"
            f"<h1>{marker} title</h1>"
            f"<p>{marker} first substantive paragraph about the topic"
            " and its details.</p>"
            f"<p>{marker} second substantive paragraph with additional"
            " information.</p>"
            f"<h2>{marker} details</h2>"
            f"<p>{marker} more body text that should survive extraction.</p>"
            "</article></body></html>"
        )
        return page_snapshot(url, html)

    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = chat(client, "python", max_results=2, max_pages=1)

    assert response.status_code == 200
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    assert content.index("First title") < content.index("Second title")
    assert "First more body text that should survive extraction." in content
    assert "Second more body text that should survive extraction." in content


def test_chat_splits_an_embedded_url_from_the_query(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        {
            "title": "Summarize",
            "url": "https://example.com/hit",
            "content": "summarize",
        }
    ]
    searched: list[str] = []

    def fake_search(query: str, *, pageno: int = 1, timeout_s: float = 0.0) -> Any:
        searched.append(query)
        return {"results": hits}

    fetched: list[str] = []

    def fake_fetch(url: str, *, total_timeout_s: float | None = None) -> Any:
        fetched.append(url)
        marker = "Seed" if "seed" in url else "Hit"
        html = (
            f"<html><head><title>{marker}</title></head><body><article>"
            f"<h1>{marker} title</h1>"
            f"<p>{marker} first substantive paragraph about the topic"
            " and its details.</p>"
            f"<p>{marker} second substantive paragraph with additional"
            " information.</p>"
            f"<h2>{marker} details</h2>"
            f"<p>{marker} more body text that should survive extraction.</p>"
            "</article></body></html>"
        )
        return page_snapshot(url, html)

    monkeypatch.setattr("app.orchestrator.fetch_search_response", fake_search)
    monkeypatch.setattr("app.orchestrator.fetch_target_page", fake_fetch)

    response = chat(
        client,
        "summarize https://example.com/seed https://example.com/seed2 please",
        max_pages=1,
        max_results=2,
    )

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert searched == ["summarize"]
    assert "https://example.com/seed" in fetched
    assert "https://example.com/seed2" in fetched
    assert "https://example.com/hit" in fetched
    assert content.index("Seed title") < content.index("Hit title")
    assert "Seed more body text that should survive extraction." in content


def test_validation_error_carries_the_openai_type(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        headers=headers(),
        json={"messages": []},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["type"] == "invalid_request_error"
    assert error["message"]


def test_unauthorized_error_carries_the_openai_type(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "q"}]},
    )

    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"


def test_missing_route_carries_the_openai_type(client: TestClient) -> None:
    response = client.get("/nope", headers=headers())

    assert response.status_code == 404
    assert response.json()["error"]["type"] == "not_found_error"


