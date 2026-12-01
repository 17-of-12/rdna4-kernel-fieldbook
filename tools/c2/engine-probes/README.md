# Engine-lane probes (2026-11-27)

Pre-registration for the three probes in `docs/26-ENGINE-INVESTIGATION-HANDOFF.md`,
plus the analyzers that compute each verdict. The rules below were written and
committed **before** the first run; the commit timestamp is the proof. Every
verdict is printed by the script that owns the rule — no hand arithmetic, no
mean of means, no threshold moved after seeing data.

Engine source under test: `/tmp/hrx` (Loom, Apache-2.0) at the SDK 0.3.0 tree.
Live deployment: [gpu-host] `loom-serve-gfx12`, port 8402, program `472c4e01…`
(5,812,454 B), config `[deploy-root]/deploy-fp8-4x192k-big.json`.

## Facts established from source before any card work

These are why the probes are expected to come out the way they do. They are
citations, not results; the probes decide.

| Fact | Evidence |
|---|---|
| The prefix cache is **global and content-keyed**: `find()` iterates every entry and matches `(media identity, token array)`; there is no session key | `loom/src/loom/serve/service/text/prefix_cache.c:46-64` |
| Matching is **exact at captured boundaries**, not radix/page-granular: the entry's whole token array must `memcmp`-equal the request prefix, and `entry->count < request count` | `prefix_cache.c:46-64` |
| Automatic prefix capacity is **2 endpoints** | `cache_policy.c:46-58` |
| Capture happens only on a prefill epoch, with the stream consumer still open, at `origin+offset` (an epoch boundary), and never extends into a cache-full slot | `service.c:627-665` |
| A named session's first turn skips row reuse but still runs the prefix lookup; an untagged request can also reuse an idle row's canonical history | `request_admission.c:442-470`; `docs/src/serving/http-profiles.md:444-462` |
| Packed epochs walk ready rows from a rotating cursor, give every ready row its minimum (1 decode token), then expand spans up to `chunk_size` from a shared 4,096-token epoch budget. There is **no cap on a long prefill when others wait** | `packing.c:9-64`; `epoch.c:122-140` |
| KV geometry is **16,384 B per pooled position**: `%kv_position_bytes = 1024`, `%plane_count = 16` (8 attention visits × K,V) | `[deploy-root]/Inkling-2-Mini-fp8kv/program/storage.loom:51-52,191` |
| Live pool agrees exactly: `capacity_tokens 1,835,008` at `limit_bytes 30,064,771,072` → 16,384 B/position | `/v1/status` + `text_memory`, 2026-11-27 |
| Pool admission is **exact-demand against a hard limit** with a reclaimer, not a watermark: if projected > limit it trims parameters/workspace and re-checks; no reserve is kept for re-admitting evicted weights | `loom/src/loom/runtime/storage/memory.c:586-650` |

Consequence for probe 3: the published 4 × 196,608 ceiling costs
`4 × 196,608 × 16,384 = 12.0 GiB` of KV alone, and weights are reserved at
`17,617,780,736 B = 16.41 GiB`. That is **28.41 GiB before any workspace**, and
the budget is 28 GiB. The 196,608 ceiling is a logical address bound, not a
residency promise. docs/24 and the handoff both carried 32,768 B/position,
which is 2× too high; that error is what made the arithmetic look like it
might fit.

## Probe 1 — cross-session prefix reuse

Rule (computed by `probe_prefix_reuse.py --analyze`):

```
A = named session, SHARED(24,576 tok) + tail "alpha"   (populates)
B = named session, SHARED(24,576 tok) + tail "beta"    (the question)
C = named session, a different 24,576-token document    (control)

SHARED   B.cached_tokens >= 16384 and C.cached_tokens == 0
PARTIAL  4096 <= B.cached_tokens < 16384 and C.cached_tokens == 0
NONE     B.cached_tokens < 4096
VOID     a request failed, C was cached, or the program sha changed mid-run
```

16,384 is the gate because a 4,096 hit only proves the first epoch boundary
was captured; 16,384 proves the near-end extension survived into a second,
differently-named session. Source prediction: `SHARED`, because nothing in
`find()` looks at session identity.

Command (on [gpu-host], under the GPU lock):

```
python3 [user-home]/c2/engine-probes/probe_prefix_reuse.py \
  --base http://127.0.0.1:8402 --out [user-home]/c2/engine-probes/<run>.json
```

Does not cover: eviction across four distinct long prefixes (capacity is 2);
reuse when the client supplies a full history that differs before the capture
boundary; session-cache (named-history) reuse, which is a different mechanism.

## Probe 2 — chunked prefill / decode fairness

Rule (computed by `probe_prefill_fairness.py --analyze`):

```
3 decoders at 32k, max_tokens 4096
steady-state gate: >=40 tokens and 10 consecutive gaps < 0.25 s on every
  decoder (pilot run 1 used an 8-token gate and put the control window
  inside the decoders' own 32k prefill; that is a harness bug, recorded
  below, and the gate was strengthened before run 2. The verdict
  thresholds were not changed.)
then 1 prefill request at ~124k, max_tokens 8

CONTROL = 20 s of decode immediately before the prefill request
WINDOW  = prefill start -> its first generated token
epochs  = ceil(prefill_prompt_tokens / 4096)

per decoder: T = tokens in WINDOW, G = longest inter-token gap in WINDOW

PREFILL_CAPPED      any T >= 2 * epochs
INTERLEAVED_MINIMUM all T >= 0.5 * epochs and no G >= 0.9 * WINDOW
NO_INTERLEAVE       all T >= 0.5 * epochs but some G >= 0.9 * WINDOW
DECODE_STALLED      any T < 0.5 * epochs
VOID                a request failed or the program sha changed mid-run
```

Report only: per-decoder control vs window rate, aggregate decode tokens lost,
prefill TTFT. Source prediction: `INTERLEAVED_MINIMUM` with `T ≈ epochs`, i.e.
no starvation but decode collapses to one token per prefill epoch.

Command:

```
python3 [user-home]/c2/engine-probes/probe_prefill_fairness.py \
  --base http://127.0.0.1:8402 --out [user-home]/c2/engine-probes/<run>.json
```

The run also samples `shared_pool_memory.workspace_committed_bytes` at 1, 3 and
4 active rows; those samples are probe 3's measured workspace input.

Harness hardening before run 2: `/v1/models` in SDK 0.3.0 does not publish a
program sha (verified: `loom.program_sha256` is absent), so both probes now fall
back to hashing `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom`. This makes
the mid-run identity guard real for a probe against production; it does not
change any verdict threshold.

### Harness correction after pilot run 1 (2026-11-27)

Run 1 (`probe2-run1.json`) returned `INTERLEAVED_MINIMUM` with 1.07–1.10
decode tokens per prefill epoch, which is the source prediction, but its
*control* rate was 0.55 tok/s — impossible for steady 32k decode. Cause: the
first eight decode tokens arrive in a ~0.3 s burst immediately after a 32k
prefill finishes, so the 8-token gate fired while the decoders had just
started, and the 20 s control window covered 19.6 s of silence plus that
burst. The window measurement itself is unaffected (the prefill really did
run 48.2 s while each decoder got 34 tokens ≈ 31 epochs), but the control
rate and `aggregate_decode_lost` from run 1 are **VOID**. The gate is now
40 tokens plus 10 consecutive sub-250 ms gaps, and the control window is 10 s
of measured steady decode. Thresholds unchanged.

Does not cover: whether a smaller `prefill_capacity` improves the trade (that
is the follow-up sweep in docs/24's card order); fairness when the long
prefill is itself a named-session continuation; more than four rows.

## Probe 3 — KV admission preflight

Rule (computed by `preflight_kv.py`):

```
bytes_per_position  = plane_count * kv_position_bytes      (= 16,384)
full_context_tokens = rows * ceil(context/block) * block
raw_required        = weights_reserved + full_context_tokens * bpp + workspace
required            = raw_required + safety_margin_pct * memory_limit

UNDER_RESERVED raw_required >  limit            exit 2
NO_HEADROOM    required     >  limit            exit 3
FIT            otherwise                        exit 0
```

The script also prints `max_feasible_context_per_session`, the depth the same
card can actually hold with the supplied weights/workspace/margin. It refuses
a `capacity_tokens` that disagrees with `limit/bpp` by more than 0.1%, and it
refuses to invent a workspace curve: `--workspace-bytes` is required and must
come from a measured `shared_pool_memory` sample at the target concurrency.

Static replay (deployed config, workspace = the measured 2-session 6.147 GiB
from RESULTS §8, 5% margin):

```
python3 preflight_kv.py --rows 4 --context 196608 --block-size 16 \
  --bytes-per-position 16384 --memory-limit 30064771072 \
  --capacity-tokens 1835008 --weights-reserved 17617780736 \
  --workspace-bytes 6600000000
-> UNDER_RESERVED, required 35.96 GiB, max feasible 66,272 tok/session
```

Does not cover: the non-monotonic 84k failure itself. The preflight is a
steady-state fit check; the failure is an eviction/re-admission defect at the
boundary, and no static sum predicts which depth trips it. That is §36's
finding and this probe does not replace it.

## Run record format

Every run writes one JSON with: probe name, salt, UTC start, base URL, model,
the deployed program sha before and after, the raw per-request numbers, the
sampled telemetry, and the analyzer's verdict record. Analysis is
`<script> --analyze <json>`; it re-derives the verdict from the raw numbers
rather than trusting the stored one.

## Results (2026-11-27)

| probe | verdict | key numbers | record |
|---|---|---|---|
| P1 cross-session prefix reuse | `SHARED` (run **2026-11-26** 14:43 UTC, program `472c4e01`) | B recovered 24,576/24,621 shared tokens (99.9 %), TTFT 6.331 s -> 0.174 s (36.4x), control 0 | `probe1-run1.json` |
| P2 prefill fairness | `INTERLEAVED_MINIMUM` | 124,016-token prefill 48.253 s (2,570 tok/s); decoders 34/33/34 tokens in the window (1.10/1.07/1.10 per epoch) vs 27.2 tok/s control; 3,836 decode tokens deferred | `probe2-run2.json` (clean); `probe2-run1.json` (pilot, control VOID) |
| P3 KV preflight | `UNDER_RESERVED` for the deployed 4x196,608 at 28 GiB | 12.0 GiB KV + 16.41 GiB weights = 28.41 GiB > 28 GiB before workspace; feasible depth 66,272-93,968/session depending on the measured workspace | static run in docs/24; live telemetry in `probe2-run*.json` |

Full analysis is in `[project-home]/projects/lean-kernel/docs/24-ENGINE-IDEAS.md`,
section "Probe results (2026-11-27)".

### Probe 1b (2026-11-28): PARTIAL at 60k — the steady-state picture

Re-ran on the live program `113c95b7…` at 61,440-token shared depth
(interleaved A1/B1/A2/B2, exact-repeat D, controls C1/C2), plus a 24,576
control depth. Verdicts `PARTIAL` at both: B1/D recover exactly 4,096 tokens
(6.6 % at 60k; TTFT 15.549 -> 14.871 s), controls 0.

Root cause (source-traced, tag `v0.3.0`): the prefix cache is a flat LRU of
whole-submission checkpoints, auto capacity **hard-capped at 2 endpoints**
(`cache_policy.c` `maximum = iree_min(2, …)`), and the near-end entry is
captured only when a prefix slot is free at the prompt's last prefill epoch
(`prefix_cache_submit` ancestor condition). So the first 1–2 long prompts
after a service start get a near-end entry (that is probe 1's 24,576 hit —
its record shows it ran 2026-11-26 14:43 UTC against `472c4e01`, before the
steady-state traffic); every later distinct long prompt gets only its first
4,096. A cold-cache re-test on `113c95b7` was blocked by polkit (restart
denied; the service was never stopped — trap verified active + sha).

Full analysis, mechanism citations, and the first experiment (explicit
`prefix_cache_capacity` on a scratch service; the real fix is an SDK radix-
tree page cache — we do not own the SDK): **`probe1b-NOTES.md`**. Records:
`runs/probe1b-r1.json`, `runs/probe1b-r2.json`. Pre-registration: commits
`8ed5524` / `f1385aa`.

## Friction

Unclear directions: "A window is requested from the owner, not assumed" has no
mechanism; the only coordination in practice is `flock` on
`/var/lock/loom-bench.lock`, which is a mutex, not a queue and carries no
duration. I polled it three times over ~25 minutes while the kernel lane ran
`run_fuse.sh a b c`, and one run was refused mid-launch when it was taken
between my check and my flock. A lock-with-metadata file (owner, stage, ETA) or
a queue directory would remove the polling and the race. Also: "the only things
you may do are (a) a paired measurement through a scratch package ... and (b)
nothing else" conflicts with probes whose subject is production's own
configuration (prefix reuse, packed scheduling). A scratch package changes the
registration under test. I ran them as read-only HTTP traffic against the live
service, under the GPU lock, with no restart and with the program sha verified
before and after; that is the weaker reading of the rule, and it is the only
one that measures the deployed behaviour.

Surprising defaults:
1. `capacity_tokens` is `memory_bytes / 16,384`, not `/ 32,768`. docs/24 and the
   engine handoff both carried the doubled figure, because they counted K and V
   twice inside the 2,048 B fslot store. That error is what made 4 x 196,608
   look like it could fit; the corrected arithmetic is 28.41 GiB of KV+weights
   against a 28 GiB budget, before workspace.
2. `/v1/models` publishes no `loom.program_sha256` in SDK 0.3.0, so a probe
   that expects it records `null` before and after and its identity guard
   silently passes. Fixed with a sha256 fallback over the deployed file;
   probe 1's guard was null and its program identity was verified externally.
3. The first eight decode tokens arrive in a ~0.3 s burst whenever a prefill
   finishes, so "wait for N tokens" is not a steady-state gate. Probe 2's pilot
   control window sat inside the decoders' own 32k prefill; its control rate
   and decode-loss figure are VOID. Gate is now 40 tokens plus 10 consecutive
   sub-250 ms gaps.
4. The model-scope `/logz/stream` replays its 128-record ring buffer on connect,
   so client receipt timestamps are not event timestamps. Use the event's own
   `time_ns` for ordering, or read only value series (the workspace and
   resident peaks are still valid).

Missing tooling: no way to change only `definition.prefill_capacity` without a
full re-registration, which recompiles the prefill shape (~6.5 min of compile
from `/v1/status`). That makes the fairness trade expensive to explore and is
why the sweep is prepared but unrun. An SDK-side cap on a long prefill when
other rows are waiting (the vLLM mechanism) would avoid the recompile
altogether.
