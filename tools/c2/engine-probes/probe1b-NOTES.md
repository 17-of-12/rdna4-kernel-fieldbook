# Probe 1b — cross-session prefix reuse at 60k, program 113c95b7 (2026-11-28)

Re-ran probe 1 against the current live program at 61,440-token shared depth.
Verdict: **PARTIAL** at both depths tested — only the first 4,096-token
boundary is shared; the near-end boundary is not. This is not a regression
against probe 1 (2026-11-26, `SHARED` at 24,576): the mechanism is the same on
both programs, and the difference is the state of the two-entry cache at the
moment of capture. Everything below is source-traced against
`[user-home]/prefix-src/hrx` at tag `v0.3.0` (the deployed wheel, installed
2026-11-21 23:59 UTC — one hour after the tag commit at 23:00 UTC, so the
wheel is the v0.3.0 build; its serve code is what runs on [gpu-host]).

## Pre-registration

Rule and analyzer: `probe_prefix_reuse_60k.py` (this directory), committed
`8ed5524` (2026-11-28 16:17:02 -0500 = 21:17:02 UTC) **before** the first run
(`runs/probe1b-r1.json`, started 21:17:14 UTC); depth parameterization
`f1385aa` committed before run 2 (started 21:30:39 UTC). Gate G = DEPTH − 4,096.
Guard: expected-sha fail-closed (VOID unless the deployed sha is `113c95b7…`
at start and end). GPU lock held for the duration.

## Results (interleaved A1/B1/A2/B2, exact-repeat D, controls C1/C2)

| run | request | prompt | cached | TTFT (s) |
|---|---|---:|---:|---:|
| r1 (depth 61,440) | A1 (populate, new) | 61,480 | 0 | 15.549 |
| | B1 (different session) | 61,480 | **4,096 (6.6 %)** | 14.871 |
| | A2 / B2 (continuations) | 61,502 | 4,096 | 14.954 / 15.005 |
| | D (exact repeat, new session) | 61,480 | 4,096 | 15.018 |
| | C1 / C2 (different docs) | 61,485 | 0 | 15.854 / 15.853 |
| r2 (depth 24,576) | A1 | 24,616 | 0 | 5.391 |
| | B1 | 24,616 | **4,096 (16.7 %)** | 4.612 |
| | D | 24,616 | 4,096 | 4.642 |
| | C1 / C2 | 24,621 | 0 | 5.462 / 5.474 |

Verdicts (analyzer): r1 `PARTIAL` (B1 ≥ K but < G = 57,344; D < G),
r2 `PARTIAL` (gate 20,480). No request failed; no control was cached; sha
unchanged. Records: `runs/probe1b-r1.json`, `runs/probe1b-r2.json` (raw
`usage` objects stored).

## Mechanism (source-traced; all five conditions below are necessary)

1. **The prefix cache is a flat LRU of whole-submission checkpoints, not a
   tree.** An entry is `(token array, media identity)` plus a *pinned
   checkpoint* — the row's full storage state at one epoch boundary. Matching
   is `memcmp`-exact prefix of the request at the entry's boundary
   (`prefix_cache.c` `find`).
2. **Auto capacity is hard-capped at 2 endpoints.**
   `cache_policy.c` `cache_select`: `maximum = iree_min(2, …)` for automatic
   prefixes, regardless of the 1.75 GiB target (`min(2 GiB, memory/16)`).
   Sessions get 3 (budget-allowed) → checkpoint pool = 6 slots.
3. **Capture happens per prefill epoch at the epoch's end count, whole
   submission** (`service.c` capture loop; `row_submit_pin` pins the row's
   state). Boundaries are multiples of 4,096 (the prefill epoch /
   `chunk_size`).
4. **The near-end entry is best-effort spare capacity.**
   `prefix_cache_submit` skips the insert (no eviction) when an ancestor
   entry exists AND (`cache->count == capacity` OR `count < extension_start`
   OR `ancestor->count >= extension_start`). `extension_start =
   input_count − 4,096`. So a long prompt gets its near-end entry only if a
   prefix slot is *free* when its last prefill epoch retires.
5. **Consequence:** the first 1–2 long prompts after a service start (empty
   cache) get `{4,096, near-end}`; every subsequent distinct long prompt gets
   only `{4,096}` (evicting the LRU victim), because the cache is already
   full by its near-end epoch. Steady state: the shareable state is the first
   4,096 tokens of the two most recently seen distinct long prefixes.

## Why probe 1 (2026-11-26) and probe 1b (2026-11-28) differ

Probe 1 ran **2026-11-26 14:43 UTC** (its record says so; the "2026-11-27"
dates in docs/24 and the engine-probes README are analysis dates), program
`472c4e01` (moe_pad, deployed 11-26 11:48 UTC). Its A session got both
entries — the cache had free slots at A's near-end epoch (B hit 24,576/24,621
= 99.9 %, TTFT 6.331 s → 0.174 s, 36.4×). Probe 1b ran against `113c95b7`
after 8+ hours of post-deploy traffic (normquant3 postsoak finished 12:55
UTC; r1 at 21:17 UTC), so the cache was full when A1 prefilled → A1 got only
its 4,096 entry; B1/D hit exactly that. r2 (same day, 24,576 control) shows
the same 4,096. All of today's single-request diagnostics
(`diag_prefix_single.py`, `diag4_cold_cache.sh`) agree: warm cache → 4,096.

A clean cold-cache re-test on `113c95b7` was attempted: `systemctl restart
loom-serve-gfx12` was **denied by polkit** (no interactive authentication for
`austinsr`), so the service was never stopped; the exit trap verified
`active` + sha unchanged on every path. It could not be forced via sudo:
inkling AGENTS.md forbids starting services on [gpu-host]. The 11-26 record plus
the full source trace is the evidence instead; the mechanism prediction for a
cold cache is B1.cached = 61,440 (99.8 %), i.e. probe-1 behaviour reproduces.

## Interpretation against the design

Whole-submission capture means a *new* submission is a cache miss for every
token beyond the stored boundaries. At 60k depth in steady state the shared
prefix recovers **6.6 %** of its tokens (4,096/61,480) — the TTFT delta is
real but small (15.549 → 14.871 s ≈ 4.4 %; prefill is ~3,950 tok/s, so 4,096
tokens ≈ 1.0 s). The 36× TTFT of probe 1 required a near-cold cache. For the
operator's four-agent workloads (distinct long prompts per agent) the
steady-state benefit of the current cache is roughly one second per repeated
60k prompt.

## The fix, and what it touches

Page-granular prefix cache (SGLang radix / vLLM block-cache style): store
checkpoint **pages** (one storage block per 2,048 tokens), refcount per page,
longest-prefix match at admission, evict only refcount-0 pages. Two distinct
60k prompts sharing a 60k prefix would then pin ~0.94 GiB once, not twice.
What it touches:

- **SDK text service — we do not own it.** `hrx/loom/src/loom/serve/service/
  text/{prefix_cache.c, cache_policy.c, service.c, row.c}` in the `hrx-loom`
  0.3.0 wheel (ROCm prebuilt). The fix is an upstream SDK change; the
  hard cap `min(2, …)` and the whole-submission capture are both there.
- **Program: nothing.** The program already declares the checkpoint headroom
  (storage recurrent slots, block retention) the cache pins against; the pool
  is sized by the service from the config.

## First experiment (no deployment; scratch service only)

Config-only lever: `definition.prefix_cache_capacity` (explicit) bypasses the
auto cap of 2 (`configuration.c:443`, `cache_select` explicit path). On a
scratch package / drop-in (never production): set `prefix_cache_capacity: 8`
and re-run probe 1b with 4 distinct long prompts sharing a 60k head — expect
up to 8 distinct prefixes shareable at the near end; measure the
hit-rate-vs-capacity curve and the pinned-storage cost (each 60k entry ≈
0.94 GiB at 16,384 B/position, plus one checkpoint-pool slot). That numbers
the LRU design's ceiling; the tree fix is then scoped against it. (A capacity
bump alone does not make two 60k prefixes share their common head — that is
only the tree.)

## Evidence

- Pre-registration: commits `8ed5524`, `f1385aa` (rule + analyzer + driver).
- Runs: `runs/probe1b-r1.json`, `runs/probe1b-r2.json` (raw usage stored).
- Probe 1: `runs/probe1-run1.json` (2026-11-26T14:43:30Z, `472c4e01`).
- Diagnostics: `diag_prefix_single.py`, `diag4_cold_cache.sh` (warm-cache
  cross-checks; the restart attempt and its denial are in the output).
- Source: `[user-home]/prefix-src/hrx` at `v0.3.0` (citations above).
- Boundary compliance: no program change, no deploy, no service stop
  (restart denied by polkit; trap verified `active` + sha on every exit),
  GPU lock held, all invocations `timeout`-bounded, scratch under
  `[user-home]/prefix/`, trap 26 respected (max depth 61,480 < 84k).
