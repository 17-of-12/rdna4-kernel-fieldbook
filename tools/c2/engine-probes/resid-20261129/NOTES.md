# Residency regression window — 2026-11-29 ([gpu-host], GPU1, program `113c95b7…`)

## Question

After the pool's retained cache fills, `4x124k` stops becoming resident
(`503 model residency is waiting for capacity` on every request until restart),
while the same 4x124k worked repeatedly earlier the same day (134.84 / 129.20
tok/s post-normquant3-soak; 124.78 / 124.31 cap8 soak). State-dependent, not a
program capacity wall. Fix it, or characterise the mechanism and measure the
impact of the fix.

## Verdict

**Characterised; a fix exists and is measured, but it is an SDK design defect,
not something we can patch (we do not own the wheel).**

1. The failure is **deterministic and reproducible** (reproduced twice this
   window, §Reproductions).
2. A single rejected deep round **terminally kills the model registration**:
   every subsequent request (even 4k, even /tokenize) gets `503` with the
   stored error until the process restarts. No self-recovery without
   `--workspace_idle_ms` (§Mechanism, step 4).
3. **`--workspace_idle_ms=15000` (pool idle trim) converts the permanent
   stuck state into a self-healing one** and restores repeated deep rounds
   (§W3). Recommended for the production flags; measured, not assumed.
4. The 28 GiB pool is **at the wall for this workload**: `4x124k`
   (= 4 × (124,224 prompt + 32,768 max-token stride) rows) fits on a *fresh*
   service with < 0.5 GiB headroom. Any prior deep activity (even 4×60k × 2)
   fills the committed charge to 98.5 %, after which the next deeper
   concurrent round is rejected. Smaller `--memory_bytes` is strictly worse
   (§W2): at 24 GiB a *fresh* 4x124k is rejected outright.

## Reproductions (all on the live service, bounded, trap-restore)

### R1 — escalation ladder (`run2-20261129T034259Z`)

Fresh service, then: 4×60k → 4k probe → 4×60k → probe → 4×60k → probe →
4×60k → probe (all fresh-salt concurrent rounds) → **4×84k**.

| stage        | committed GiB | cached GiB | outcome                     |
|--------------|---------------|------------|-----------------------------|
| fresh+smoke  | 19.13         | 0.04       | 200                          |
| 4×60k #1     | 26.63         | 0.01       | 4/4 200 (Δ +7.5)             |
| 4×60k #2     | 27.57         | 0.94       | 4/4 200 (Δ +0.94)            |
| 4×60k #3,#4  | 27.57         | 0.94       | 8/8 200 (plateau, 98.5 %)    |
| 4k probes    | 27.57         | 0.94       | all 200 (reuse within plateau) |
| **4×84k**    | 27.69         | **21.99**  | **4/4 503 → registration `failed`** |

Stuck state: `registration: failed`, `tokenize: false`, error
`code 8 RESOURCE_EXHAUSTED "model residency is waiting for capacity"`,
weights streamed out (cached 21.99), `released_bytes` 36.7 GiB cumulative,
`pending 0 / releasing 0`. Identical to the field incident.

### R2 — concurrent external traffic (W3 stage A, `run-w3-20261129T042828Z`)

On the restart-for-W3 service, a **concurrent consumer on :8402** (not this
window's traffic) pushed 20 requests / 1.4 M input tokens in the first ~5 min,
filling committed to 29.67 GiB (98.7 %) before our stage A. Stage A (4×60k)
then failed (RemoteDisconnected after 24 s) → same terminal failure.
Reviewer note: something else is hammering `:8402`; the "fresh service"
assumption for W3 was invalidated by it.

## Mechanism (SDK code paths, prefix tree `~/prefix-src/hrx`)

1. **Fill (logical budget).** `runtime/storage/state_budget.c::fits`
   reserves `private_peak + full weight extent (16.41 GiB) + workspace
   headroom` and counts `resident_bytes` = live row demand, **including rows
   retained for named sessions**. Comment in the file: *"Native allocator
   availability and idle slab caches are not scheduling inputs."* Row state
   lives in a growing arena; committed slabs ratchet up to the largest
   concurrent row set (measured: +7.5 GiB on the first 4×60k round, +0.94
   after) and are only shed by idle trim (§3).
2. **Rejection.** First 4×84k at the 27.57 GiB plateau: logical gate fails
   (new 4×84k rows + weights + peak > 28 GiB) → each request 503 in ~0.9 s
   (`runtime/parameter/residency.c::loom_runtime_residency_acquire_wait`:
   `try_admit` fails, pool pending ops = 0 to drain, gives up →
   `RESOURCE_EXHAUSTED "model residency is waiting for capacity"`).
3. **Terminal escalation.** After the activity retires, the finite
   registration's explicit warmup runs
   (`serve/server/model_registration.c::loom_serve_model_finite_activate`
   → `runtime/parameter/activation.c::loom_runtime_activation_poll`
   → `residency_activate` = `acquire_wait` + release, text
   `service/text/model.c:891`). The warmup's non-admission is joined into the
   registration status
   (`serve/server/registry.c::loom_serve_registry_fail`) and
   `registry_advance` transitions `READY && !ok(status)` → RETIRING →
   destroy → **FAILED** (model removed from `/v1/models`, tokenizer off,
   name slot retained). The residency layer provides DEFERRED admission +
   queued retry for exactly this situation, but the warmup path escalates
   instead of deferring.
4. **503-everything thereafter.** `serve/server/router.c`:
   `if (state->removal || !iree_status_is_ok(state->status))` →
   `reject_unavailable_model` → **503 with the stored status message** for
   every subsequent request. No re-registration is attempted while the
   condition persists; `incarnation` stays 1.
5. **Why it "worked earlier the same day".** Fresh service: 19.13 GiB
   committed; the first deep activity lands below the wall. Any prior deep
   activity ratchets committed to the plateau, after which the same workload
   is rejected. That is the state dependence.

## W1 — idle release on the stuck state (no trim flag): **no recovery**

30 × 4k probes at 20 s spacing (10 min), against the R1 stuck state:
all 503; pool state bit-identical every sample (committed 27.65, cached 22.0,
pending 0, releasing 0, no trims); **service request counter never
incremented** (the 503s are rejected at the router before service admission).
Without an idle-trim policy the failure is permanent until process restart.

## W2 — smaller `--memory_bytes` (24 GiB, fresh service): **worse**

- 4×124k (124,270 prompt tokens each): **4/4 503 immediately** —
  `retained state leaves insufficient completion capacity; release a
  checkpoint, lower max_tokens, or use elastic backing with a larger memory
  budget` (RESOURCE_EXHAUSTED) — while committed was still 0.19 GiB (weights
  not even loaded): the logical budget reserves the full weight extent +
  arena + 4×124k strides against 24 GiB and fails before touching memory.
- 4k probe after load: 200 (committed 20.5 GiB).
→ 28 GiB is the minimum for this workload, and only while the retained cache
  is empty. No smaller value "prevents the retained cache from starving
  residency" — the starvation comes from retained/committed row demand, not
  from the pool size.

## W3 — `--workspace_idle_ms=15000` (idle trim): **self-heals + restores rounds**

Same 28 GiB card plus `--workspace_idle_ms=15000` (weights kept; trims
workspace/arena slabs after 15 s idle). Contaminated start (R2), so the useful
sequence is:

| t | event | committed | cached |
|---|-------|-----------|--------|
| A | 4×60k at 29.67 (pre-filled) → fail → registration `failed` | 29.46 | 29.31 |
| +25 s | **idle trim window: registration recovers (same incarnation 1)** | 27.63 | 0.46 |
| C | **4×124k → 4/4 success** (full prefills, ttft 39–116 s under 4×124k concurrency) | 27.63 | 0.46 |
| +25 s | trim (released 46.3 → 78.3 GiB cumulative) | 27.63 | 0.34 |
| D | **4×124k again → 4/4 success** | 27.63 | 0.34 |
| later | quiet idle → **registration `failed` again** (code 8, same message) | 27.44 | 27.30 |

So the trim flag (a) releases the committed ratchet, (b) unblocks the
re-activation that restores a terminally-failed registration within one idle
window, and (c) restores repeated 124k-scale rounds when ≥ 15 s separate
rounds. It does **not** make the steady state sustainable: 4×(124k+32k) rows
≈ 10.2 GiB arena + 16.4 GiB weights + peaks sits within ~0.5 GiB of the 28
GiB limit, so after a deep round the next warmup can fail again (observed
after D). The card is oversubscribed for 4 concurrent 124k+32k sessions.

## Fix impact (measured)

| candidate | restores 4x124k? | self-heals stuck state? | cost |
|-----------|------------------|-------------------------|------|
| `--memory_bytes=24gib` | **no** (fresh 4×124k rejected) | no | faster wall |
| (nothing, status quo) | only on a fresh service | **no** (10 min observed) | restart per incident |
| `--workspace_idle_ms=15000` | **yes, with ≥15 s gaps between deep rounds** (8/8 4×124k measured) | **yes** (one idle window) | re-fail possible right after a deep round; re-commit latency after trims |
| (SDK-side, filed) | see report | see report | — |

## Restored state

Production drop-in restored to the original (`--pool_backing=elastic
--memory_bytes=28gib`, no idle flag), daemon-reload + restart, registration
`ready`, 4k smoke probe 200 (549 prompt tokens, 6.3 s). Backup of the
original drop-in: `[user-home]/resid/systemd-dropin-backup-20261129T040743Z/`.
If the idle-trim fix is adopted, add `--workspace_idle_ms=15000` to the
drop-in ExecStart (that is the only change W3 used).

## Instrumentation notes

- `resid_probe.py`: stream-level rejections are now detected (SSE `error`
  events; empty stream with no usage → reported as rejection, not 200); the
  512-token probe doc is cached to disk so probes work while the model is
  terminally failed (tokenize off); runs rounds honour `--max-new` (was
  hardcoded 64) and `--abort-after-s`.
- Records: `[user-home]/resid/run2-20261129T034259Z/` (R1),
  `run-retry-20261129T035638Z/` (W1), `run24-20261129T041300Z/` (W2),
  `run-w3-20261129T042828Z/` (W3), `stuck-status.json` (R1 stuck snapshot).
- The `io_uring operation type 10 failed (32)` entries in logz are the
  client-aborted connections from the abort stage (status 9 CANCELLED) —
  benign, not a fault.
