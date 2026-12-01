# cap8-deploy-20261128 — gate and deploy `prefix_cache_capacity: 8` (deploy-doc only)

**This is a pre-registration.** It is committed before the first production
write of this window. The gate is computed by the scripts in this directory
(`cap8_benefit_probe.py --analyze`, the `--verdict` phase of
`run_cap8dep.sh`), never by hand (trap 20).

Window date: 2026-11-28 (UTC). Card: [gpu-host] GPU 1 (`0000:64:00.0`, R9700) only.
Everything runs under `[user-home]/cap8dep/` scratch (trap 22).
Program `113c95b7…` is **never touched** — the only production file changed is
the deploy doc `[deploy-root]/deploy-fp8-4x192k-big.json`.

## What is being deployed

The production deploy doc gains exactly two JSON additions, both under
`definition`:

1. `"prefix_cache_capacity": 8` — the functional change. The automatic path
   resolves to `iree_min(2, …)` (`cache_policy.c`); the explicit field
   bypasses it (`configuration.c:449` field table, verified at SDK v0.3.0
   source). Probe 1c (`engine-probes/probe1c-NOTES.md`, pre-registered
   `e915998`, window 2026-11-28 22:17–22:44 UTC) measured this exact field
   on a scratch drop-in running the production program file:
   - **cap8: `HEAD_RECOVERED`** — the shared 61,440-token head recovered
     whole (99.98 % `cached_tokens`) at **0.19 s TTFT vs 15.8 s cold (≈84×)**
     for every session sharing it, steady state.
   - **cap2 (production doc): `PARTIAL`** — 4,096 tokens (6.6 %), 0.75 s saved.
   - Cost: measured 4.0–4.3 GiB (13–14 %) of the 28 GiB pool at four 60k
     sessions, **no refusals, one benign LRU eviction**; hits add 0 pinned
     bytes (shared checkpoint pages, `state_row_try_restore` retain).
2. `"options": {"notes": …}` — a documentation line (why 8). It lives in
   `definition.options` because the SDK deploy-doc parser is **strict**:
   unknown keys at the top level or in `definition` are refused
   (`configuration.c` `loom_serve_model_configuration_field_visit` →
   "unknown model field", verified at SDK v0.3.0 source). `definition.options`
   is the free-form object slot (kept verbatim, `configuration.c`
   `loom_serve_model_configuration_options`); Inkling's `@prepare` declares
   `%options: buffer` but never reads it (verified in the deployed
   `prepare.loom`: the name appears only in the signature, line 79). The
   mandatory dry run (below) canaries the whole doc before the deploy.

Candidate doc: `deploy-cap8.json` in this directory (pinned sha in
`pins.json`). No `notes` key is placed anywhere the parser rejects; if the
dry run ever shows the service failing to start under the candidate, the
rollback path restores the backup and this window stops.

## The risk named explicitly (pool fit at four 196,608-token sessions)

Pool: `--memory_bytes=28gib` = 30,064,771,072 B = 28.0 GiB;
`pool.capacity_tokens` = 1,835,008; KV = **16,384 B per pooled position**
(docs/24 P3, source- + telemetry-verified).

| term | tokens | bytes | GiB |
|---|---:|---:|---:|
| 4 session rows @ 196,608 (absolute ceiling) | 786,432 | 12,884,901,888 | 12.00 |
| + 4 pinned deep heads @ 124,433 (operating depth; near-end 120,337 + 4,096 entry per distinct head — the largest pinned-entry set a 4-session workload can produce: one per session) | 497,732 | 8,154,841,088 | 7.59 |
| + small entries on the remaining 4 capacity-8 endpoints (shared-head or 4,096-token entries, ≤ 4 × 4,096) | ≤ 16,384 | ≤ 268,435,456 | ≤ 0.25 |
| **corner KV total** | **≤ 1,300,548** | **≤ 21,308,178,432** | **≤ 19.85** |
| pool | 1,835,008 | 30,064,771,072 | 28.00 |
| **headroom after corner KV** | ≥ 534,460 | ≥ 8,756,592,640 | ≥ 8.15 |
| − measured workspace peak (probe 2 run 1, 3×32k prefills + 1 decode) | 387,108 | 6,342,369,280 | 5.91 |
| **residual at the absolute corner** | ≥ 147,352 | **≥ 2,414,223,360** | **≥ 2.25** |

- 4 × 196,608 rows + 4 pinned 124,433 deep heads + 0.25 GiB of small
  entries + peak workspace
  = 12,884,901,888 + 8,154,841,088 + 268,435,456 + 6,342,369,280
  = **27,650,546,720 B (25.75 GiB) ≤ 30,064,771,072 B (28.0 GiB)** →
  **it fits, with ≥ 2.25 GiB residual** at the absolute corner (rows at the
  full 196,608 ceiling AND four full 124k deep-head pins AND the worst
  measured workspace).
- At the operating depth (rows at ~124,433, not 196,608) the same sum is
  22,920,486,912 B (21.35 GiB) → **6.65 GiB residual**. Comfortable.
- The one corner that does **not** fit: four 196,608-token sessions that
  have *all* completed (4 pinned near-ends @ 192,512 = 770,048 tokens,
  retained) while 4 rows @ 196,608 (786,432 tokens) are still resident
  plus the workspace peak (387,108 tokens) = **1,943,588 tokens =
  31.84 GiB > 28.00 GiB pool** (and > the pool's 1,835,008-token capacity
  by 108,580 tokens). Structurally, that co-residency is impossible — the
  pool must reclaim the *reclaimable* row blocks during the fourth prefill,
  which is the designed elastic behaviour and exactly the regime where the
  trap-26 admission stall can appear. It is also past the preflight-feasible
  residency (docs/24 P3: max feasible context 66,272/session at 5 % margin;
  "a logical address bound, not a residency promise"), and the workload this
  window serves never approaches it (soak at ~124,433; benefit probe at
  122,944). The mixed corner that *is* reachable — rows at the 196,608
  ceiling with pins captured at the 124,433 operating depth (3 pins @
  192,512 + 4 rows @ 196,608 + workspace = 1,751,076 tokens = 26.72 GiB)
  — still fits, with 1.28 GiB headroom. Capacity 8 therefore does not lower
  the residency ceiling — it reallocates pool bytes toward retained
  checkpoints inside what the rows can already reach.
- Caveat (stated, not hidden): under elastic backing the 28 GiB is an
  admission budget, not a physical line — the physical line is the 32.6 GB
  card, and the measured envelope (docs/24 P3, trap 26) shows the pool
  overcommits physical VRAM (weights spill; page faults) and the known death
  is an **admission stall** ("waiting for capacity", empty model list), not
  an OOM. That is why the keep rule below gates on admission behaviour
  (completions, journal, faults), not on a resident-token arithmetic alone.
  **This is the first engine-lane change to touch production; the 84k×4
  failure (trap 26) is the failure mode this window is designed to catch.**

**Decision: capacity stays 8.** No reduction: the arithmetic fits at the
operating depth with 6.65 GiB residual and at the absolute corner with
≥ 2.25 GiB, and the unreachable-corner analysis above bounds the rest. If
the soak shows admission pressure anyway, the rollback path is pre-registered
below (restore → restart → hash-verified → capacity telemetry back to 2).

## Pre-registered gate (computed, not hand-judged)

State machine: `PREGATE → DRYKILL (trap proof) → DEPLOY → BENEFIT → SOAK →
VERDICT {KEEP | ROLLED_BACK}`. Any named failure before VERDICT keeps
production on the backup doc (the EXIT/INT/TERM trap of `run_cap8dep.sh`);
at VERDICT a KEEP miss triggers the automatic hash-verified rollback.
Gates: **K1** (deploy verification) ∧ **K2** (benefit on production) ∧
**K2b** (benefit survives the soak churn) ∧ **K3** (pool-pressure soak).

**K1 — deploy verification (after install + restart, all must hold):**
service `loom-serve-gfx12` active; `/v1/models` non-empty; a real completion
returns text; program sha == `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`
(size 5,849,037) and prepare sha == `3a111c8a…` untouched; deploy doc sha ==
candidate sha (pinned); drop-in sha == `1648d4f9…` (never touched);
telemetry `prefix_cache.capacity` == **8** (read from the live `logz/stream`
event past the ring head — trap 25b: `/v1/models` carries no capacity).

**K2 — benefit on production (the probe, HEAD = 122,880 tokens = 30 × 4,096,
TAIL ≈ 40, fresh salt; four sequential named sessions; measured at the
operating depth, i.e. ~123k, not 60k):**
- `H1` (head H + tail α, new session — populates): `cached_tokens` == 0
  (a match means the salted head collided → VOID).
- `H2` (head H + tail β, new session — **the question**):
  `cached_tokens` ≥ **120,000** (97.7 % of the head; expectation exactly
  122,880 per the probe-1c capture model) **and** TTFT ≤ **1.0 s**.
- `C1` (disjoint head Hc + tail α, new session — control):
  `cached_tokens` ≤ **4,096** **and** TTFT ≥ **10 s** (a 123k cold prefill
  is ~45–50 s; the control must demonstrably NOT hit).
- `H2r` (head H + tail γ, new session — repeat): `cached_tokens` ≥ 120,000
  **and** TTFT ≤ 1.0 s (LRU touch survives one interleaved disjoint head).
- Verdict label: `BENEFIT_VERIFIED` iff all four hold, else `BENEFIT_NOT_MET`;
  VOID per the probe's rule (request failed/no usage, H1 or C1 cached ≥
  4,096, a head built outside [122,880, 126,976), program sha drift, or
  telemetry capacity ≠ 8).

**K2b — benefit survives the soak churn (run immediately after soak run 2,
same probe, reusing the recorded head-h text, fresh tail, new session):**
the shared head must still pay off after 8 distinct 124k heads have churned
through the 8 capacity endpoints. PASS = `CHURN_HIT` (cached ≥ 120,000 and
TTFT ≤ 1.0 s in one request). If the specific entry was LRU-discarded by
the churn (a cache-level miss, not a service failure), the pre-registered
deterministic branch re-populates (one cold request, evidence) and requires
the hit (cached ≥ 120,000 and TTFT ≤ 1.0 s) → `CHURN_REPOPULATED`. A miss
after re-population, or any request failure, fails the gate
(`CHURN_FAILED` / `VOID`).

**K3 — pool-pressure soak (the 84k×4 shape, at the safe 124k band — trap 26
says 124k×4 is the measured-clean band and 84k×4 is the stall band, so the
soak runs 124k WITH the cache populated, which is the new variable):**
- **Soak run 1**: `c4_ladder.py` (pinned nq3 copy), depth target 184000
  (≈124,435 actual — the established four-session shape, nq3-measured), 64 decode tokens,
  temperature 1.0, four **concurrent** sessions at ~124k **while the prefix
  cache is populated** (H and Hc deep-head pins plus the 4,096-token
  entries from the benefit probe are retained). All four sessions must
  complete (64 tokens each); the ladder's built-in guard refuses any
  non-zero `cached_tokens` (fresh salted docs).
- **Soak run 2**: identical, **consecutive** (no restart between runs —
  trap 23), fresh salt → four more distinct 124k heads churn through the
  8 capacity endpoints (the worst LRU/pin pressure of the window).
- After **each** run and at each phase boundary: `/v1/models` non-empty +
  real completion (health probe), VRAM used recorded (`rocm-smi -d 1`),
  cumulative page faults for `0000:64:00.0` recorded, and the pool telemetry
  series (resident/reserved/available tokens, `prefix_cache.endpoints`,
  capacity) recorded by the probe/health marks.
- **Admission-stall criterion (the trap-26 signature)**: the journal of
  `loom-serve-gfx12` from deploy time to the end of the soak must contain
  **zero** lines matching `residency is waiting for capacity|waiting for
  capacity`, and no health mark may show an empty model list.
- **VRAM criterion**: VRAM used ≤ 32.6 GB (the physical card, `rocm-smi`
  `Used Memory (B)` ≤ 32,600,000,000 B) at every mark — a device-envelope
  sanity bound against a misread, not the discriminator (the stall, not
  OOM, is the known death). Note: with up to ~7.6 GiB of retained pins the
  pool is expected to overcommit the physical card and spill to host RAM
  under elastic backing (the nq3 cap-2 soak held 29.08 GB clean; the cap-8
  steady state is expected to saturate the card).
- **Faults criterion — EVIDENCE, not a gate (named deviation from the nq3
  non-increasing rule, pre-registered here)**: this candidate INTENTIONALLY
  adds up to ~7.6 GiB of retained pinned entries versus the cap-2 baseline,
  and the elastic backing's designed response to exceeding the 32.6 GB
  physical card is bounded host-RAM page faults — so a non-increasing-faults
  rule would reject the deploy's own designed behaviour. A fault *loop* (the
  dangerous case) manifests as stalled or pathologically slow completions,
  which the completion, TTFT, c4-completion-under-timeout, and journal
  criteria gate directly. Every mark's fault count is recorded for the
  report; a fault storm is a TRAP-ALERT item for the reviewer, not a silent
  pass.
- **Pool-envelope record (evidence, not a gate)**: the resident-token
  trajectory at every mark, the max resident seen, the endpoint count
  (must stay ≤ 8 — above 8 the doc did not take effect), and the
  pinned-entry delta across `H1` (expect ≈ 122,880 ± 4,096 tokens = the
  whole head at 16,384 B/token, per the probe-1c capture model; a 2× delta
  is a cost-model surprise → recorded + investigation, the K3 admission
  criteria still decide).

**K4 — keep rule (numeric; computed by `--verdict`):**
KEEP iff K1 ∧ K2 ∧ K2b ∧ K3 (all of it) hold. Otherwise ROLLED_BACK:
restore the sha-verified doc backup (`.new` + `mv`), restart, and verify —
deploy doc sha == backup sha, program sha == `113c95b7…`, prepare sha ==
`3a111c8a…`, drop-in sha == `1648d4f9…`, service active, `/v1/models`
non-empty, real completion, telemetry `prefix_cache.capacity` back to **2**
(the automatic cap). A rollback that does not verify by hash is
TRAP-ALERT + manual intervention, and is reported as such.

## Trap proof (required before the real deploy; trap 29)

`--drykill` (after `--pregate`): back up the doc (sha sidecar in
`[user-home]/deploy/`), install the candidate, restart, verify K1's
capacity==8 + completion, then the driver kills **itself** (subshell
`sleep 15; kill -TERM $$`) — the EXIT/TERM trap must restore the backup doc,
restart, and verify active + doc sha + program sha + capacity==2. SIGKILL is
untrappable; the idempotent restore (`--pregate` state + `reconcile`-style
manual path in the README of this window) is the belt-and-braces path, as in
probe 1c. The dry run is also the canary for the `options.notes` field: if
the service does not come up under the candidate, the trap restores and the
window stops with a named error before the real deploy.

## Boundaries

- GPU 1 only; nothing on GPU 0 (`loom-serve-qwen35`) or `[gpu-host]-gpu-api`.
- The deploy doc is the only production file changed; the program and
  prepare are hash-verified untouched at every phase; the drop-in is
  hash-verified untouched.
- **Nothing at 84k** (trap 26): the deepest prompts in this window are
  ~124,433 tokens (the c4 shape) and 122,944 (the benefit probe).
- Every invocation bounded: `timeout` on every ssh call, every on-[gpu-host]
  command, every probe request (300 s), every c4 run (900 s), every restart
  (600 s), the readiness loop (600 s), the journal scan (60 s).
- The pre-registered rule is computed by script (trap 20); this README and
  the scripts are committed before the first production write.

## Files

| file | role |
|---|---|
| `README.md` | this pre-registration (rule + arithmetic + keep rule) |
| `deploy-cap8.json` | the candidate deploy doc (the only production content) |
| `pins.json` | pinned shas: candidate doc, c4_ladder.py, health_probe.py, cap8_benefit_probe.py, run_cap8dep.sh, README.md |
| `cap8_benefit_probe.py` | K2 probe + analyzer + selftest (runs on [gpu-host]) |
| `run_cap8dep.sh` | window driver: pregate/drykill/deploy/benefit/soak/verdict, trap-restore on every exit path |
