# cap8-deploy-20261128 — RESULTS: **VERDICT KEEP — deployed and standing**

Window: 2026-11-28 23:18–23:33 UTC. Card: [gpu-host] GPU 1 (`0000:64:00.0`, R9700).
Rule: `README.md` (pre-registered, committed `914d058` before the first production write).
Program: `llm.loom` `113c95b7adade76d…` — **unchanged** (deploy-doc-only change).
Candidate doc: `deploy-cap8.json` sha `2521af2f…` (= live doc `dbf2947d…` + exactly
`definition.prefix_cache_capacity: 2→8` and `definition.options.notes`, verified by the
driver's diff check at every phase).

## Final state (verified 2026-11-28 23:33:52 UTC, read-only)

- `[deploy-root]/deploy-fp8-4x192k-big.json` sha `2521af2f…` (the candidate)
- `loom-serve-gfx12` active; `/v1/models` lists `inkling-fp8-4x192k`; real completion OK
- pool telemetry: `prefix_cache.capacity = 8`, `capacity_tokens = 1,835,008`, endpoints 2,
  resident 123,120
- rollback file (hash-verified): [gpu-host] `[user-home]/deploy/deploy-fp8-4x192k-big.json.pre-cap8.20261128T231921Z`
  sha `dbf2947d…` + sha256 sidecar

## Gate results (all from the pinned records in `[user-home]/cap8dep/`)

**K1 — deploy verification: PASS.** `--deploy` 23:24:33 UTC: active, models, real
completion, doc == candidate, program/prepare/drop-in sha-untouched, capacity = 8.

**K2 — benefit on production: PASS (`BENEFIT_VERIFIED`).** Head 122,896 tokens
(target 122,880; prompt 122,926 incl. 30-token tail), salt `10a47ced`, 23:24:38–23:26:05 UTC:

| request | role | cached_tokens | TTFT |
|---|---|---|---|
| H1 | first (cold) | 0 | 38.753 s |
| H2 | repeat, new session | **122,880** | **0.286 s** |
| C1 | disjoint control head | 0 | 39.089 s |
| H2r | repeat after interleaving | **122,880** | **0.286 s** |

135× TTFT reduction on the repeated head. Pool: endpoints 0→3, resident +229,552 tokens
across the phase (pin + finished-session rows), VRAM 19.95 GB → 28.27 GB (18.55 → 26.29 GiB),
page faults flat at 134.

**K2b — benefit survives the soak churn: PASS (`CHURN_REPOPULATED` — pre-registered
acceptable branch).** After both c4 soaks (8 distinct 124k heads churned through the 8
capacity endpoints) the benefit head had been LRU-evicted — CHURN_A: cached 0, TTFT
39.208 s. Deterministic branch: re-populate (CHURN_B: cached 122,880, TTFT 0.204 s), then
CHURN_C: cached 122,880, TTFT 0.284 s → hit confirmed. Note for the reviewer: the soak is a
worst-case adversarial churn (8 disjoint heads ≈ the whole slot space). Under the expected
production shape — many sessions repeatedly sharing a few long heads — the shared head is
LRU-favored (MRU) and the hit is durable; the cap8-probe window already showed the durable
case (61,440/61,440 cached, 0.19 s vs 15.8 s cold, on cap8 scratch).

**K3 — pool-pressure soak: PASS.**

| mark | time | VRAM | faults | healthy |
|---|---|---|---|---|
| pregate | 23:19 | 18.55 GiB | 134 | yes |
| post-deploy | 23:24 | 18.55 GiB | 134 | yes |
| pre-soak-1 | 23:26 | 26.29 GiB | 134 | yes |
| post-soak-1 | 23:29 | 28.05 GiB | 134 | yes |
| post-soak-2 | 23:32 | 28.05 GiB | 134 | yes |

- c4 soak 1: rc 0, 4/4 sessions @ 124,437 prompt tokens, aggregate 124.78 tok/s, wall 168.7 s
- c4 soak 2 (consecutive, no restart — same ExecMainPID 3825981 pre/post): rc 0, 4/4,
  124.31 tok/s, wall 169.1 s
- cached_tokens all zero in both runs (per-run salts — no cross-run contamination)
- VRAM peak 30,149,591,040 B (28.05 GiB) ≤ 32.6 GB card envelope
- page faults flat at 134 across all marks (zero new faults — the retained pins fit in
  device memory at this workload depth; the evidence-only deviation from the nq3
  non-increasing rule was not needed)
- journal `waiting for capacity` lines since deploy: **0** (the trap-26 signature never fired)

**K4 — keep rule: KEEP** (`verdict.json`: `{"verdict": "KEEP", "reasons": []}`, 23:33:36 UTC).

## Window incidents (all caught by the pre-registered gates; none affected production)

1. **PROD_SHA transcription typo** (1 char dropped) — caught by `--pregate` before any
   write. Fixed, re-pinned, committed `0f7f267`. This is the gate doing its job.
2. **Pre-init telemetry snapshot** — a just-restarted service's first `text_memory` event
   reports `capacity=0` (pool not yet initialized); the first `--drykill` read it and the
   trap correctly could not verify (TRAP-ALERT). The trap restored the backup either way;
   production was never on the candidate unverified. `telemetry_capacity` now polls past
   `0` snapshots; `--drykill` re-run **PASSED** (23:21:11 UTC: candidate K1-verified at
   capacity 8, self-TERM, trap restored + restarted + verified capacity 2 + real
   completion). Committed `9ef0ca5`.
3. **Restore trap reverting a verified deploy** — `--deploy` succeeded (K1 OK) but the
   EXIT trap unconditionally restored the backup. Production stayed on the backup doc
   (harmless); the fix is the `RESTORE_ON_EXIT` flag (restore on failure/drykill only).
   Re-run `--deploy` stood. Committed `d79e203`.
4. **Probe record field** — top-level `error` read `running H2r` (stale progress
   indicator) on a fully successful run. Cosmetic; fixed before the churn re-use of the
   probe. Committed `abec84d`.

## Commits (inkling repo)

- `914d058` pre-registration (rule + probe + driver + candidate doc + pins)
- `0f7f267` PROD_SHA typo fix
- `9ef0ca5` telemetry polls past pre-init capacity=0
- `d79e203` RESTORE_ON_EXIT (verified deploys not reverted)
- `abec84d` probe progress-field fix
- (this file) results

## Benefit summary (the user-visible change)

Sessions that return to a shared long context no longer re-pay the full prefill: on
production, a 122,880-token shared head rejoin is 0.286 s TTFT instead of 38.75 s (135×),
at a measured cost of ~2 GiB of retained pool memory per pinned head (resident deltas in
`benefit.json`) and zero page-fault growth at the 124k×4 soak depth. Under cap 2 the same
shape evicted the head between requests (cap8-probe window: PARTIAL, 4,096/61,440 cached,
6.6 %).
