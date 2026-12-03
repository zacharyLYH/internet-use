# API endpoints

Base URL: `http://127.0.0.1:8000` by default.

Every endpoint except `GET /health` requires `Authorization: Bearer <key>`, where the key is a non-comment line in `data/api_keys.txt`.

## At a glance

| Method | Path | Auth | What it does | Response |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | no | Liveness check. | `{"status":"ok"}` |
| `POST` | `/v1/chat/completions` | yes | OpenAI-compatible chat completion; the answer is the page Markdown. | OpenAI chat envelope |
| `POST` | `/v1/audio/transcriptions` | yes | OpenAI-compatible speech-to-text proxy. | `{"text":"..."}` |

`/v1/chat/completions` runs the extraction pipeline on a FIFO worker. The response is the Markdown only; per-page diagnostics (status, errors, media) are written to `data/traces.sqlite3`.

## Common behavior

- **Auth:** `Authorization: Bearer <key>`. Missing or wrong key → `401` with `error.code = "unauthorized"`.
- **Request ID:** every response carries `X-Request-ID`. Error bodies repeat it as `request_id`.
- **Error envelope:** every error looks like this:

  ```json
  {
    "request_id": "…",
    "error": {
      "message": "…",
      "type": "invalid_request_error",
      "code": "invalid_request"
    }
  }
  ```

  `error.type` is the OpenAI-style class (`invalid_request_error`, `authentication_error`, `permission_error`, `not_found_error`, `rate_limit_error`, `server_error`). `error.code` is the service-specific code listed below.

- **Body limits:** `MAX_REQUEST_BYTES` (default `1,000,000`) for everything except transcriptions, which use `MAX_AUDIO_BYTES` (default `25,000,000`). Over the limit → `413` with `error.code = "request_too_large"`.
- **Queueing:** chat uses one worker. Queue full → `503 queue_full`; the caller waited longer than `QUEUE_WAIT_S` → `504 queue_timeout`; shutdown → `503 service_unavailable`.
- **Tracing:** every request writes `api.ingress` to `data/traces.sqlite3`. Authenticated pipeline requests add auth, `request.started`, and per-stage events. Tracing down → `503 trace_unavailable`.

## `GET /health`

No auth. Returns:

```json
{ "status": "ok" }
```

It is still traced (`api.ingress`) and still gets `X-Request-ID`. If tracing is unavailable it returns `503 trace_unavailable`.

## Where are the page details?

The HTTP response only carries Markdown. Per-page diagnostics are in the trace database (`TRACE_DB_PATH`, default `data/traces.sqlite3`):

- `fetch.completed` / `fetch.failed` — final URL, status code, content type, warnings, error code.
- `extraction.completed` — `extraction_state` (`extracted` / `empty`), markdown byte counts.
- `media.completed` / `media.failed` — platform, duration, transcript source/state/chars.
- `request.completed` — `outcome` (`completed` / `completed_with_errors`) and `counts` (`selected`, `fetched`, `extracted`, `empty`, `failed`, `transcribed`).

Correlate by `X-Request-ID`.


## `POST /v1/chat/completions`

The OpenAI-compatible view. Point an OpenAI SDK at `http://127.0.0.1:8000/v1` and read `choices[0].message.content`.

### Request

```json
{
  "model": "any",
  "messages": [
    { "role": "user", "content": "how do heat pumps work" }
  ],
  "max_results": 5,
  "max_pages": 3
}
```

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `messages` | array | — | Required, at least one. |
| `model` | string | `"internet-use"` | Echoed back in the response. There is no upstream chat model; the extraction pipeline is the "model". |
| `max_results` | int | `5` | Optional override, 1–20. |
| `max_pages` | int | `3` | Optional override, 1–10. |

Extra fields (`temperature`, `stream`, `top_p`, …) are accepted and ignored. Streaming is not supported.

**How the query/URL is chosen:** the last message with text content is used, preferring `role: "user"`. `content` may be a string or a list of parts; text parts are joined with newlines, non-text parts are ignored. If the text is an absolute `http(s)` URL it runs in URL mode; otherwise it runs in query mode.

### Response

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 1796297568,
  "model": "any",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "<rendered Markdown>" },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
}
```

- `content` is every non-empty page's Markdown, joined with a blank line, in fetch order, untruncated.
- An extraction with no pages is a successful answer with `content: ""` (HTTP 200), not an error.
- This endpoint returns **only** the OpenAI envelope. It does not include per-page diagnostics; correlate `X-Request-ID` with `data/traces.sqlite3` for those.

### Errors

Same envelope as the rest of the API. Common ones: `400 invalid_request` (no text message), `503 queue_full`, `504 queue_timeout`, `502 search_failed`.


## `POST /v1/audio/transcriptions`

OpenAI-compatible multipart upload. Proxies to the configured STT provider (`STT_BASE_URL` + `STT_MODEL` + `STT_API_KEY`).

### Request

`multipart/form-data`:

| Field | Required | Notes |
| --- | --- | --- |
| `file` | yes | Audio file. The media pipeline uploads mp3; wav/flac/ogg also work. The provider must accept mp3. |
| `language` | no | Overrides `STT_LANGUAGE` for this request. Omit to auto-detect. |
| `model` | no | Accepted but ignored; the configured `STT_MODEL` is used. |
| `response_format` | no | Must be omitted or `json`. Anything else → `400 invalid_request`. |

### Response

```json
{ "text": "hello" }
```

A silent/empty transcript is a successful answer: HTTP 200 with `{"text": ""}`.

### Errors

| Status | `error.code` | When |
| --- | --- | --- |
| `400` | `invalid_request` | Unsupported `response_format`, empty upload. |
| `413` | `request_too_large` | Upload over `MAX_AUDIO_BYTES`. |
| `503` | `stt_not_configured` | No STT endpoint/model/key configured. |
| `502` | `upstream_stt_failed` | Provider returned an error or was unreachable. |
| `502` | `upstream_stt_invalid_response` | Provider returned something other than `{"text": "..."}`. |

## Status and error codes

| Status | `error.code` | Meaning |
| --- | --- | --- |
| `400` | `invalid_request` | Bad body, no text message, unsupported form value. |
| `401` | `unauthorized` | Missing or invalid bearer key. |
| `404` | `not_found` | Unknown route (for example `/v1/models` or `/v1/search`, which are not implemented). |
| `413` | `request_too_large` | Body/audio over the configured limit. |
| `500` | `internal_error` | Unhandled failure. |
| `502` | `search_failed` | SearXNG request failed. |
| `502` | `normalization_failed` | Search response could not be normalized. |
| `502` | `upstream_stt_failed` | STT provider request failed. |
| `502` | `upstream_stt_invalid_response` | STT provider response was unusable. |
| `503` | `queue_full` | The shared worker queue is full. |
| `503` | `service_unavailable` | The service is shutting down. |
| `503` | `stt_not_configured` | Transcription requested without STT settings. |
| `503` | `trace_unavailable` | Trace storage is unavailable. |
| `504` | `queue_timeout` | The request waited longer than `QUEUE_WAIT_S`. |

## Which endpoint should I use?

- **`/v1/chat/completions`** — an OpenAI SDK or any client that wants the page text. The response is lossy: no per-page status, no failure reasons, no media details. Use `X-Request-ID` and the trace DB when you need those.
- **`/v1/audio/transcriptions`** — you already have an audio file and want text; it does not fetch or search anything.
- **`/health`** — liveness only; no auth.

