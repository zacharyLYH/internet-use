# SPEC — OpenAI-compatible chat completions

Status: implemented. Scope: internet-use only.

## Symptom

`POST /v1/chat/completions` carries the OpenAI name but not the OpenAI response shape. It answers with the native extract payload:

```json
{ "request_id": "…", "outcome": "completed", "pages": [ … ], "counts": { … } }
```

There is no `choices`. An OpenAI-compatible client reads `choices[0].message.content`, gets nothing, and reports an empty result even though the page was fetched and rendered. Errors have the same problem: they carry `code` and `message` but no `type`.

Practical effect: a caller wired for the OpenAI shape can never see a successful extraction. The service looks like it returns nothing.

## Required behaviour

The endpoint returns the standard chat-completion envelope, with the rendered Markdown as the assistant message:

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 1796297568,
  "model": "…",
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

- `content` is the page Markdown, whole and untruncated. Several pages read as one document in fetch order.
- An extraction that yields no pages is a successful empty answer, not an error.
- `model` reflects the caller's model when one was supplied.
- Errors follow the OpenAI error envelope: `error.message`, `error.code`, `error.type`.
- The chat response is the OpenAI envelope only. Per-page diagnostics (status, errors, media) are written to the trace database, not returned over HTTP.

## Hard blockers

1. **The relevance filter rejects everything.** On query input, the filter answers with an empty keep list for essentially every request: in a recent run, 53 of 62 filter events dropped all candidates while the search engine returned dozens of hits per page. A correct envelope does not help while `pages` is always empty.
2. **The filter model cannot do structured output.** The configured filter model returns an empty selection when asked for strict JSON-schema output, and returns correct URLs when asked without it. This is a capability limit of the model the gateway resolves, not a prompt-wording problem. "The filter model honours strict JSON schema" is a hard requirement for query mode.

Both claims are checkable locally: `data/traces.sqlite3`, table `trace_events`, `event_type = 'relevance.completed'` carries `kept_count` and `dropped_count` per call, and `data/llm.env` names the model the filter uses.

## Out of scope

Streaming, token accounting, tool/function calling, embeddings, and `/v1/models`. The transcription endpoint, auth, queueing, and tracing are unchanged.

## Acceptance

- An OpenAI SDK typed call to `/v1/chat/completions` returns a completion whose `content` is the rendered Markdown, not empty.
- A plain query returns at least one page and non-empty content.

## Implementation notes

- `app/main.py` wraps the extraction in `ChatCompletionResponse`, which contains only the OpenAI fields. It is the only HTTP extraction surface; per-page diagnostics stay in the trace database. `choices[0].message.content` is the non-empty page Markdown joined with `\n\n` in fetch order.
- Errors keep `error.code`/`error.message` and add `error.type` (`invalid_request_error`, `authentication_error`, `permission_error`, `not_found_error`, `rate_limit_error`, or `server_error`).
- `app/relevance.py` no longer falls back to `response_format=json_object` when strict schema is rejected. If the model rejects strict schema (`400/404/422`) or answers with an empty `keep` list, the filter fails open: `relevance.failed` carries `llm_structured_output_unsupported` / `llm_empty_selection` and the pipeline keeps every hit.
- The old failure mode (56 of 65 `relevance.completed` events with `kept_count = 0`) is now a fail-open path, so query mode fetches pages instead of returning an empty result.
