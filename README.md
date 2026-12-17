# internet-use

Self-hosted search, scraping, and transcription. Send a query or a URL, get Markdown back. It speaks enough OpenAI to be dropped into an OpenAI SDK client.

## What you need

Python 3.12, Docker (SearXNG runs there), Chrome, and ffmpeg if you want video and audio transcribed. Production drives headed Chrome against a real profile, so start it from a logged-in desktop session rather than a headless box.

## Start it

```bash
make start
```

That installs dependencies, creates `data/api_keys.txt` and prints the bearer key, starts SearXNG, and serves the API on `http://127.0.0.1:8000`.

The first run also offers two optional OpenAI-compatible services. Both are written to `data/` with `0600`:

- `data/llm.env` drops unrelated search results before pages are fetched. Redo it with `make llm-config`.
- `data/stt.env` transcribes video and audio pages. Redo it with `make stt-config`.

Leave an API key blank and that feature stays off. Both fail open, so a broken endpoint never fails a request.

## Endpoints

`POST /v1/chat/completions` takes an OpenAI chat body. The last message with text is read as a URL if it parses as one, otherwise as a search query. `choices[0].message.content` is the Markdown of everything it managed to read.

`POST /v1/audio/transcriptions` is an OpenAI-compatible multipart upload returning `{"text": "..."}`. It proxies to your STT provider and fetches nothing.

`GET /health` is liveness and needs no key. Everything else wants `Authorization: Bearer <key>`.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"any","messages":[{"role":"user","content":"how do heat pumps work"}]}'
```

The body carries the answer and nothing else. Per-page detail (status codes, which transport read the page, media and transcript state, timings) is written to `data/traces.sqlite3`, and every response has an `X-Request-ID` so you can find those rows. `make db-init` recreates the table, `make db-drop` deletes it.

Errors look like `{"request_id": "...", "error": {"message": "...", "type": "...", "code": "..."}}`. The `code` is the specific one, for example `unauthorized`, `invalid_request`, `queue_full`, `queue_timeout`, `request_timeout`, `domain_wait`, `search_failed`, `stt_not_configured`, or `trace_unavailable`. Request bodies are capped at 1 MB, audio uploads at 25 MB, and a request over either gets `413 request_too_large`.

## Settings

Everything is an environment variable with a default, so an empty environment works. Defaults sit next to the field they configure in `app/main.py` and `app/pipeline.py`. The ones worth knowing:

| Variable | Default | What it does |
| --- | --- | --- |
| `FETCH_PARALLELISM` | `5` | How many pages of one request are fetched at once. |
| `REQUEST_TIMEOUT_S` | `420` | Budget for a whole request, queue wait included; startup rejects a value below the stage budgets. |
| `DOMAIN_WAIT_S` | `10` | How long a request waits for a busy host before failing. |
| `SEARXNG_URL` | `http://localhost:49731` | Where SearXNG listens. |
| `TRACE_DB_PATH` | `data/traces.sqlite3` | Trace database location. |
| `MAX_MARKDOWN_CHARS` | `100000` | Longest Markdown kept per fetched page. |
| `MAX_MEDIA_DURATION_S` | `1200` | Longest video it will transcribe. |

## Tests

```bash
make test
```

Unit tests and the end-to-end tests run against a stub site on localhost, and the end-to-end tests drive a real headless Chrome. `RUN_LIVE_TESTS=1 .venv/bin/pytest tests/test_httpfetch_integration.py` hits X, Reddit, and Hacker News for real; it is skipped otherwise.

## Other commands

```bash
make stop            # stop the app and SearXNG
make browser-profile # open the Chrome profile to sign in somewhere
make db-init         # recreate the trace database
make db-drop         # delete the trace database
```

`make stop` uses `pkill`, so it can take other uvicorn processes with it.
