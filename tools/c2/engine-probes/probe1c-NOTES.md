# Probe 1c — prefix capacity 2 vs 8 (the config-only experiment)

Window: 2026-11-28 22:17:55 – 22:44:04 UTC ([gpu-host]; clock recorded at each
driver start: host `Sat Nov 28 10:17:55 PM UTC 2026`, service start
timestamps 07:47:11 EST pre-window → 17:33:33 EST after the final restore).
GPU 1 only. Program `113c95b7…` throughout (verified at window start,
mid-run, and at every restore). Nothing at 84k (max prompt 61,485 tokens).
Every invocation bounded (`timeout` on every probe request, driver phase,
and ssh call).

## Pre-registration

Rule, analyzer, and drivers committed at `e915998` **before the first
card-touching invocation**: `probe_prefix_reuse_cap.py` (the analyzer,
self-tested on 14 cases), `run_cap_window.sh` (arm deploy + trap-restore
driver), `run_cap2.sh`, `reconcile_cap8.sh`. Gate G = 61,440 (the whole
shared head): HEAD_RECOVERED / PARTIAL / NONE / VOID as in the script's
docstring; VOID also fires when P1 (the group's new head) or a control is
cached, when the deployed sha drifts, when a head document builds short,
or when the *measured* effective capacity (telemetry
`prefix_cache.capacity`) is not in {2, 8}.

Design upgrade over probe 1b (per the task): two **disjoint** 60k setup
prompts first (S1, S2) so the cache is in steady state before the group
arrives, then four distinct 61,480-token prompts sharing one 61,440-token
head (P1 populates; P2/P3/P4/P1r/P2r are the question, each a new named
session), with two disjoint-head controls (P0a, P0b) interleaved.

## Arms

- **cap8**: scratch drop-in (`serve-variant deploy`) running the
  **production program file** under a scratch deploy doc that differs from
  `[deploy-root]/deploy-fp8-4x192k-big.json` by exactly one field:
  `"prefix_cache_capacity": 8` (proven by JSON-diff at setup). The
  explicit field bypasses the automatic `iree_min(2, …)` cap
  (`cache_policy.c` / `configuration.c:449`). Effective capacity verified
  **from the service's own telemetry** before the probe ran
  (`arm effective: prefix_cache.capacity=8`, 22:29:42Z).
- **cap2**: the restored production service (automatic cap 2; telemetry
  showed `capacity: 2` throughout the run). No config change for this arm.

## Trap proof (required, done twice)

1. **SIGTERM**: dry run `dryrun1` deployed the arm, then received SIGTERM
   during the (broken) capacity-verify step. The EXIT trap restored
   production in 16 s and verified active + sha `113c95b7…`
   (22:24:13Z → 22:24:29Z).
2. **Failure exit**: dry run `dryrun2` (verifier bug, below) exited via
   `ARM_CAPACITY_NOT_EFFECTIVE` → trap → restore verified 22:25:30Z →
   22:25:46Z.
SIGKILL is untrappable; `reconcile_cap8.sh` (idempotent) is the
belt-and-braces path and was not needed.

The production drop-in was backed up fresh by the window
(`backup/10-variant.conf`, sha `1648d4f9…`, byte-identical to what
production ran) and restored from that backup on every exit path. Final
state verified at 22:46:31Z: service active, drop-in sha == backup sha,
ExecStart == production deploy doc, program sha `113c95b7…`.

Two driver/probe bugs were found and fixed *during* the window (both
would have produced a false result or lost the record; neither touched
the rule): (a) the capacity verifier read the fresh service's ring replay
which contains pre-registration heartbeats with `capacity: 0`, and only
printed at read-timeout — fixed to sample the live event past the ring
head and retry until the capacity actually equals 8; (b) `Telemetry.stop`
was shadowed by a `self.stop = False` flag, crashing in `finally` after
the request loop (run `cap8a` lost its record this way); renamed to
`_stop`. The re-run (`cap8b`) is the recorded cap8 result.

## Results (analyzer output, verbatim fields)

**cap8 — verdict: HEAD_RECOVERED** (raw: `runs/probe1c-cap8-cap8b.json`)

| req | cached | TTFT (s) | note |
|---|---|---|---|
| S1, S2 | 0 | 15.66, 15.77 | disjoint setups, steady state |
| P1 | 0 | 15.83 | group head populates (VOID guard clean) |
| P2 | 61,440 | 0.190 | the question: full head recovered |
| P0a | 0 | 15.86 | disjoint control: clean |
| P3 | 61,440 | 0.190 | |
| P4 | 61,440 | 0.188 | |
| P0b | 0 | 15.88 | disjoint control: clean |
| P1r | 61,440 | 0.188 | repeat, new session |
| P2r | 61,440 | 0.188 | repeat, new session |

Recovery fraction of head: 0.9998 for all five group members. Cold
TTFT in the same run: 15.8 s → hit TTFT 0.19 s (≈84×).

**cap2 — verdict: PARTIAL** (raw: `runs/probe1c-cap2-cap2a.json`)

| req | cached | TTFT (s) |
|---|---|---|
| S1, S2 | 0 | 15.57, 15.71 |
| P1 | 0 | 15.78 |
| P2 | 4,096 | 15.02 |
| P0a | 0 | 15.84 |
| P3 | 4,096 | 15.05 |
| P4 | 4,096 | 15.06 |
| P0b | 0 | 15.89 |
| P1r | 4,096 | 15.07 |
| P2r | 4,096 | 15.06 |

6.6% recovery; a "hit" saves only one 4,096-token epoch (~0.75 s of a
15.8 s prefill). Confirms the probe 1b steady-state measurement.

## Cost side (measured from the model-scope `text_memory` series)

Pool: 1,835,008 tokens × 16,384 B = 28.0 GiB (telemetry
`pool.capacity_tokens`).

- **Pinned bytes per entry at 60k depth** (per-phase deltas, cap8 run):
  the near-end entry (count 61,440) pins 57,344 tokens =
  **939,524,096 B ≈ 0.874 GiB** per distinct head (measured: S1 +57,344,
  P0a +57,312, and the eviction event that removed exactly one 57,344
  entry); the 4,096-depth entry pins 4,096 tokens = **67,108,864 B =
  64 MiB**; a full head's entries together ≈ 61,440 tokens ≈
  **1,006,530,560 B ≈ 0.94 GiB** (S1: 4,144 → 61,552). **Hits add
  nothing**: P2/P3/P4 delta = 0 (the hit rows share the checkpoint's pool
  pages by refcount, `state_row_try_restore` retain on the same blocks);
  at most one tail block (+4,096, measured once after P1r).
- **Capacity 8 at four 60k sessions**: measured steady state (all
  requests complete, cache full, 8 endpoints): **245,952 resident tokens
  = 4,029,577,984 B ≈ 4.0 GiB = 13.4% of the pool**, counter still
  converging upward at probe end; the all-entries upper bound is
  8 × (15 blocks for 4 heads + 1 block for 4 small) = 262,144 tokens ≈
  4.3 GiB ≈ 14.3%. **No refusals. One benign LRU eviction** (a stale
  control-head 57,344 entry, evicted on the 9th insert, 22:34:39Z in the
  series: res 241,856 → 184,512, endpoints 7 → 6 → 7).
- **Worst case, four *concurrent* 60k sessions** (my run was sequential):
  4 live rows (4 × 61,485 ≈ 245,940 tokens ≈ 4.0 GiB) + full cache
  (≤ 262,144) ≈ **508,084 tokens ≈ 8.3 GiB ≈ 27.7% of the pool** —
  still far inside 28 GiB. Capacity 8 does **not** evict or refuse under
  our pool at this workload; it would start to bite near ~9–10 pinned
  60k heads (≈ 8.4–9.4 GiB) or if long outputs extend the pinned rows.
- For contrast, cap2 steady state converged to 237,824 tokens ≈ 3.9 GiB
  (12.9% of pool, 2 endpoints) — the dominant cost (one or more 61,440
  near-end pins plus retained row blocks) is present at both capacities;
  the marginal resident cost of 8 vs 2 in this workload is small
  (≈ 0.1–0.4 GiB). The lever buys head *count*, not a cheaper byte.

Caveat on the accounting: `resident_tokens = pool.capacity − available −
pending` (`service_owner.c:74`); the trailing +4,096 steps at idle are
the counter settling after deferred trim/commit passes, so the cap8
converged value is the range above, not a point. The per-entry pin sizes
(57,344 / 4,096 tokens) are clean per-phase deltas.

## Verdict (one line)

**Scope it** — at capacity 8 the shared 60k head is recovered whole
(61,440 tokens, 99.98%) at 0.19 s TTFT vs 15.8 s cold (≈84×) for every
session that shares it, at a measured 4.0–4.3 GiB (13–14%) of our 28 GiB
pool with no refusals; the fixed 4,096-token epoch makes the gain small
**only at capacity 2** (6.6%, 0.75 s saved), so the config-only fix is
the cheap win — but the payoff is **steady-state TTFT for every request
that shares a head, not just the first requests after a restart**: the
head stays pinned (LRU-retained, hit-refreshed) as long as the cache
keeps it, and each additional sharing session costs 0 pinned bytes.

Honest framing of the 36× (probe 1b cold) result: that was the
cold-cache effect; at steady state, capacity 2 measured 6.6% recovery
(probe 1b and now cap2, 4,096 tokens / 0.75 s saved). The cap8
measurement moves the steady-state payoff to 99.98% / 15.6 s saved per
request — the bigger, durable number. The SDK page-granular change is
still worth *tracking* (it would let capacity 2 hold four 61k heads
instead of one, i.e. the same payoff at 1/4 the entry count and without
the 0.87 GiB/head pin), but it is no longer the only path: the
one-field deploy-doc change delivers 99.98% recovery today.

## What was not done

- No deployment: the production program, deploy doc, and drop-in are
  byte-identical to pre-window (verified above); the window's only lasting
  side effect is that the service was restarted (prefix cache cold) and
  now holds the two entries from the cap2 run.
- No 84k-depth run (trap 26), no [gpu-host] builds, no `[deploy-root]` writes
  (the scratch "package" was a read-copy of the deployed program for
  `serve-variant`'s sha check; the arm ran the production program file).
- The exact per-entry decomposition of the idle counter (entries vs
  retained reclaimable rows) is not fully pinned down; the measured
  per-phase deltas above are what the cost answer uses.
