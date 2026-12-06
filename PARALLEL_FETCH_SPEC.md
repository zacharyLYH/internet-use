# Spec: Intra-request parallel fetch + follow-ups

Status: planned
Scope: `app/` (pipeline, orchestrator, main), tests under `tests/`

---

## Part 1 — Parallel fetch within a single request

### Summary

Today a query request resolves to N result URLs and fetches them **strictly one
at a time** inside a single `while` loop (`app/orchestrator.py:137`,
`_next_fetch` at `app/pipeline.py:838`). A 5-page query therefore costs the sum
of 5 fetches. Cross-request concurrency (the `QUEUE_WORKERS=4` pool) does not
help a single request.

We add **intra-request parallelism**: after the search phase fixes the hit set,
all selected URLs are fetched concurrently. curl (`HttpText`) and yt-dlp
(`TranscribeMedia`) pages run truly in parallel; browser pages (`FetchPage`)
block on the single browser thread (`app/fetcher.py:99`), which is acceptable and
bounded by the request deadline. The `domain_map` gates same-host fetches.

We also **remove cross-request parallelism**: back to one request at a time
(single worker thread).

### Goals / non-goals

Goals
- Fetch all selected URLs of one request concurrently.
- Preserve the existing `Action` / `Transition` state machine shape.
- Preserve deterministic output (page order = hit order, regardless of
  completion order).
- Reuse existing fetch/clean/domain-map/deadline code unchanged.

Non-goals
- No async Playwright, no multi-process / multi-profile browser.
- No cross-request worker pool (removed).
- No change to search-phase ordering semantics.

### Architecture: two phases, one new action

The request splits into two phases:

- **Phase A — search (sequential, unchanged).** The current loop runs
  `SearchPage` (+ optional `FilterHits`) until `state.hits` is fixed. This stays
  sequential: dedupe, the `max_results` cap, and relevance all depend on order.
  Output: a `state` with fixed `hits`, `next_hit = 0`, `pages = ()`.
- **Phase B — fetch (parallel).** `_next_fetch` stops returning a single
  `FetchPage`; it returns one `FetchBatch` action carrying every remaining
  target. The outer loop sees a single action → single transition; the
  concurrency is sealed inside that action's executor.

The outer machine's contract is untouched: we swap "one page per iteration" for
"one batch per iteration."

### State-machine remodel (`app/pipeline.py`)

New types:
- `FetchTarget(url: str, ordinal: int)` — one page's identity.
- `FetchBatch(targets: tuple[FetchTarget, ...])` — an `ExecutableAction`.
- `batch_finished(state, results) -> Transition` — appends pages **sorted by
  ordinal**, advances `next_hit`, returns `Finish`. Mirrors `_page_finished`
  (`app/pipeline.py:690`) but for N pages.

`_next_fetch` becomes:
- `mode == "url"` → `Finish` (a direct URL is a batch of one; see below).
- else `targets = hits[next_hit : min(len(hits), max_results)]`; return
  `FetchBatch(targets)`, or `Finish` when empty.

### Orchestrator refactor (`app/orchestrator.py`)

New `_execute` branch for `FetchBatch`:
1. Create a **per-request** `ThreadPoolExecutor(max_workers=config.fetch_parallelism)`.
2. Emit all `action_started_event`s for the batch up front, in ordinal order (so
   the trace shows overlap).
3. Submit `_run_page(target, deadlines.child(stage_limit))` per target; join
   bounded by `deadlines.remaining()`.
4. Sort results by ordinal, emit each page's completion events in ordinal order,
   fold via `batch_finished`.
5. Shut the pool down in `finally` (cancel pending on deadline).

New `_run_page(target, deadline) -> PageResult`:
- A self-contained, **pure** copy of today's per-page path: `_next_action`
  (`app/pipeline.py:850`) → `_on_domain(...)` (`app/orchestrator.py:294`) for the
  network stage → clean.
- Retries sleep inline via `deadline.sleep`; `page_delay` becomes a per-task
  randomized pre-fetch delay.
- Reads only `config`, `domain_map` (thread-safe), `deadlines`. No shared
  mutable state.

### Result aggregation: futures, not a shared array

Do **not** pass a stateful result array by reference. Each `_run_page` returns a
`PageResult(ordinal, page, events)`; the parent owns aggregation:

```
futures = [pool.submit(_run_page, t, deadlines.child(...)) for t in targets]
results = [f.result() for f in futures]   # deadline-bounded
results.sort(key=lambda r: r.ordinal)
```

- Page-level failure is a **value, not an exception**: a failed curl / yt-dlp /
  browser page returns `ExtractedPage(extraction_state="failed", error=...)`,
  exactly as `fetch_finished` (`app/pipeline.py:391`) already produces. A failed
  task still returns; it does not abort siblings.
- Only a request-deadline / system error raises; that cancels the batch.
- The only shared mutables are `domain_map` (locks) and `deadlines`, both
  thread-safe by design.

### Direct URL requests

A `mode == "url"` request produces a `FetchBatch` with a single target. It runs
through the identical path, returns one page, and `Finish`. No special case.

### Single worker (remove the pool)

Collapse `RequestQueue` to one worker thread:
- Drop the `workers` param, `_workers_lock`, `_workers_remaining`, and the thread
  list in `app/orchestrator.py`.
- Remove `queue_workers` (`app/main.py:69`, `:78`) and `QUEUE_WORKERS`
  (`app/main.py:57`); drop the `workers=` argument at `app/main.py:180`.
- `start` / `stop` / `_fail_pending` simplify to the single thread.

### Config changes

- Add `fetch_parallelism: int = 5` to `OrchestratorConfig` + `FETCH_PARALLELISM`
  env (validate `>= 1`).
- Remove `queue_workers` / `QUEUE_WORKERS`.
- Keep `domain_wait_s`, `page_delay_*` (repurposed as per-task jitter).

### Invariants honored

1. **Determinism** — response pages ordered by ordinal (= hit order),
   independent of completion order.
2. **Cap** — batch size `= min(len(hits), max_results) - next_hit`; never exceeds
   `max_results`.
3. **Domain serialization** — at most one in-flight network stage per host, via
   the existing `domain_map` lock in `_on_domain`.
4. **Single deadline** — one `DeadlineController` per request; children use
   `deadlines.child(...)`; batch join bounded by `deadlines.remaining()`; expiry
   → `request_timeout` `Fail` (504). No task outlives the request.
5. **Pool lifecycle** — per-request pool created and joined within the action; no
   thread leak; pending cancelled on deadline.
6. **Purity** — `_run_page` is a pure function of `(target, config, deadline)`.
7. **One request at a time** — single worker thread; the bounded FIFO queue caps
   in-flight requests to 1.
8. **Browser blocking is acceptable** — a `FetchPage` task blocks its own thread
   on the single browser executor, bounded by the request deadline; it does not
   block sibling curl / yt-dlp tasks.
9. **Trace ordering** — all batch `started` events first in ordinal order, then
   completions in ordinal order; every event keeps its `ordinal`.
10. **Error isolation** — one page failing yields a failed `ExtractedPage`;
    siblings still complete; overall outcome `completed_with_errors`.

### Files touched

- `app/pipeline.py` — `FetchTarget`, `FetchBatch`, `batch_finished`; `_next_fetch`
  returns a batch; add `fetch_parallelism`.
- `app/orchestrator.py` — `FetchBatch` branch + `_run_page` + per-request pool;
  collapse `RequestQueue` to one worker.
- `app/main.py` — drop `queue_workers` / `QUEUE_WORKERS`.
- `app/domain_map.py`, `app/deadlines.py`, `app/fetcher.py` — unchanged.
- `tests/test_api_unit.py` — single-worker queue; batch concurrency (different
  hosts overlap, same host serialized); determinism under shuffled completion.

---

## Part 2 — Per-page source headers (baked)

### Problem

`_rendered_markdown` (`app/main.py:429`) joins page bodies with `"\n\n"` and
nothing else. A 3-page answer is three documents with no titles, no URLs, and no
visible boundary; a boilerplate page is appended as if it were content.

### Rule

For each page with non-empty markdown, in fetch order:

```
## {one_line(title) or one_line(final_url) or requested_url}
{final_url or requested_url}

{markdown}
```

Pages joined with `"\n\n"`. Pages with empty markdown contribute nothing (today's
behaviour, so an all-empty response is still `""`).

### Details

- `title` is normalised with `text.one_line` (`app/text.py:18`) because the
  browser path takes `page.title()` raw and it can contain newlines.
- The URL line is always emitted, even when it equals the requested URL:
  attribution is the point.
- No `---` rule: the heading already separates documents, and a horizontal rule
  is noise in a Markdown document a model will read.

### Tests (`tests/test_api_e2e.py`)

- A multi-page answer contains one `## ` header and one URL per page, in fetch
  order.
- Single-page and empty-page tests keep their existing assertions.

---

## Part 3 — Rank and diversify

### Problem

`search_succeeded` appends hits in SearXNG arrival order (`_merge_hits`,
`app/pipeline.py:397`) and `_next_fetch` walks that list. The metadata needed to
do better is already parsed into `SearchHit` (`app/parser.py:8`): `score`,
`engines`, `category`, `published`. (Note: `published` is parsed but not yet
emitted by `_hit_details` at `app/pipeline.py:887`, which currently traces only
url, title, engines, category, score.)

### Ordering (after code movement)

Today `_merge_hits` both dedupes **and** caps to `max_results` in one pass
(`app/pipeline.py:397`). That cap must move: if we cap to 5 before ranking, rank
only ever reorders 5 hits and the better hits deeper in the pool are never seen.

Target order:

```
1–5  qualifiers (normalize, url, title, per-page dedup, denylist)
6    dedup across pages  (NO cap)
7    rank + diversify    (sees the full deduped pool)
8    cap to max_results  (default 5)
9    LLM relevance
10   fetch batch (Part 1)
```

### Code movement required (call out in the diff)

- Split `_merge_hits` (`app/pipeline.py:397`) into **dedupe** (keep) and **cap**
  (move out).
- Move the `max_results` truncation to **after** the new rank step, before
  `FilterHits`.
- `search_succeeded` (`app/pipeline.py:~340`) and `relevance_finished`
  (`app/pipeline.py:~572`) are the two call sites that assume the list is already
  capped; both must be updated to the new order.
- Ranking must run on the accumulated cross-page pool, so it belongs after the
  last `SearchPage` and before `FilterHits` / `_next_fetch`.

### Heuristic: greedy MMR (maximal marginal relevance), lite

One pure function, no I/O, deterministic. "Pick the highest-scoring hit that
isn't redundant with what we've already picked."

Static base per hit:

```
max_score = max(h.score for h in pool)          # 0 if empty
norm(h)   = h.score / max_score                 # 0..1; 0 if max_score <= 0
agree(h)  = 1 + α * (len(h.engines) - 1)       # engine agreement, α ≈ 0.1
recency(h)= exp(-age_days(h) / halflife)        # halflife ≈ 90d; None → 0.0
base(h)   = norm(h) * agree(h) + β * recency(h) # β ≈ 0.2
```

Greedy selection, penalty recomputed each step:

```
selected = []
pool     = hits (with original index)
while pool:
    pick h maximizing:
        adjusted(h) = base(h)
                      - cat_penalty  * (#selected in h.category)   # 0.15
                      - host_penalty * (#selected on h.host)      # 0.25
    tie-break: lowest original index        # stable, deterministic
    selected.append(h); pool.remove(h)
return selected
```

Notes:
- `now` (for `age_days`) is an **injected parameter** to keep the function pure
  and testable; production passes the clock, tests pass a fixed date.
- `agree` is opportunistic: SearXNG decides which engines actually run (the
  `engines:` block in `searxng/settings.yml` only enables/weights them; the
  request at `app/search.py:70` could add an `engines=` param to bias it, but a
  down/blocked engine simply contributes nothing). Single-engine hits get `1.0`.

### Config

Add to `OrchestratorConfig` (env-overridable, validated `>= 0`):
`rank_cat_penalty=0.15`, `rank_host_penalty=0.25`, `rank_engine_alpha=0.1`,
`rank_recency_halflife_days=90`, `rank_recency_beta=0.2`.

### Tests (pure, table-driven)

- All-distinct categories → collapses to `base` order (score × agreement).
- 3 high-score hits in one category + 1 lower in another → the other category's
  hit is pulled to position 2.
- Two same-host hits → second demoted below a same-score different-host hit.
- Multi-engine hit outranks equal-score single-engine hit.
- Recent hit outranks equal-score old hit; `published=None` → no boost.
- Empty / single hit → unchanged.
- Shuffled input, distinct scores → identical output (determinism).
- Cap applied only after rank: a strong hit at pool position 8 survives into the
  top 5.

Lands after Part 1 and Part 2.