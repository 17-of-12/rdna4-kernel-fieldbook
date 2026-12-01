# hrx/loom SDK bug report — transient capacity rejection terminally fails a model registration

**Component:** loom-serve (serve registry / finite registration / parameter
residency), elastic pool
**Severity:** high — one rejected request can take a deployed model offline
until process restart; no operator-visible recovery path.
**Observed on:** deployed program `113c95b7…` (Inkling-2-Mini fp8-KV,
`4x192k` card: rows 4, context_capacity 196608, prefill_capacity 4096,
max_tokens 32768), `loom-serve --device=amdgpu://… --pool_backing=elastic
--memory_bytes=28gib`, R9700. Prefix tree `~/prefix-src/hrx` (paths below).

## Symptom

1. Service is healthy; pool committed sits at ~98.5 % of `--memory_bytes`
   after a few deep concurrent sessions (60k-class rows × 4).
2. A deeper concurrent round (84k–124k rows × 4) is rejected:
   `503 RESOURCE_EXHAUSTED "model residency is waiting for capacity"`.
3. The model registration then **terminally fails**: it disappears from
   `/v1/models`, `tokenize` goes false, and **every** subsequent request
   (including 4k and `/v1/tokenize`) returns
   `503 {"error":{"message":"model residency is waiting for capacity",
   "type":"loom_route_error"}}` — including requests the budget *would* have
   admitted. `GET /v1/status` shows `registration: "failed"`,
   `parameters.primary.phase: "failed"`, `incarnation` unchanged,
   `error: {code: 8, message: "model residency is waiting for capacity"}`.
4. State persists indefinitely: 10 min of idle polling showed zero pool
   movement (pending 0, releasing 0, cached unchanged) and zero
   self-recovery. Only a process restart clears it.

## Reproduction (deterministic, measured)

Fresh `--pool_backing=elastic --memory_bytes=28gib` service, then:

- 4 concurrent chat completions, 61,462-token prompts, fresh session per
  request → 4/4 succeed. Committed: 19.13 → 26.63 GiB.
- Repeat (fresh sessions) → 4/4 succeed. Committed: 27.57 GiB (98.5 %);
  plateau thereafter; 4k probes keep passing.
- 4 concurrent completions, 84k-token prompts → **4/4 503 in ~0.9 s**, then
  registration `failed` (weights stream out: cached 22.0 GiB).
- All further requests 503 until restart.

The same failure was independently triggered by ~5 min of external deep
traffic alone (pool pre-filled to 98.7 %, then any concurrent round fails).

## Code path

1. **Rejection** — `runtime/parameter/residency.c`,
   `loom_runtime_residency_acquire_wait`: `try_admit` fails the logical
   budget (`runtime/storage/runtime/parameter/residency.c:1266 (`loom_runtime_residency_fits`)`: reserves `private_peak +
   full weight extent + workspace headroom`, counts `resident_bytes`
   including session-retained row demand; *"Native allocator availability and
   idle slab caches are not scheduling inputs"*), pool pending ops = 0 to
   drain, returns `RESOURCE_EXHAUSTED "model residency is waiting for
   capacity"`. Per-request 503 — fine so far.
2. **Escalation** — after the activity retires, the finite registration's
   explicit warmup runs: `serve/server/model_registration.c::
   loom_serve_model_finite_activate` → `service/finite/registration.c::
   loom_service_finite_registration_activate` → `runtime/parameter/
   activation.c::loom_runtime_activation_poll` →
   `loom_runtime_residency_activate` (`= acquire_wait + release`,
   `service/text/model.c:891`). The same non-admission is now returned from
   the warmup, `serve/server/registry.c::loom_serve_registry_fail` joins it
   into `model->status`, and `registry_advance` takes
   `READY && !ok(status) && parameter_operation == NONE` →
   `release_service` → RETIRING → destroy → **FAILED**.
3. **503-everything** — `serve/server/router.c`:
   `if (state->removal || !iree_status_is_ok(state->status)) return
   loom_serve_router_reject_unavailable_model(…)` → 503 with the stored
   status message. The failed name slot is retained; no re-registration is
   attempted while the condition persists.

## Why this is a bug (three interacting defects)

**D1 — transient capacity failure is treated as terminal.** The residency
layer itself models this situation as *deferred* admission (DEFERRED result +
queued retry for request paths), yet the warmup/activation path converts the
first non-admission into a permanent registration failure. The rejection
condition is demonstrably survivable: while the 4×84k round was rejected,
4k probes were being admitted on the same pool. A model should not be
destroyed by a condition its own admission control can queue for. Expected
behaviour: the warmup defers (or retries with backoff) while the pool is
merely over-subscribed, and only fails on a genuine registration-level error
(corrupt parameters, device loss, …).

**D2 — committed charge ratchets; the idle trim that would release it is
off by default.** Row state lives in a growing arena; slabs committed for a
row set stay charged after the sessions end (measured: +7.5 GiB on the first
4×60k round, then a 98.5 % plateau that never comes down on its own).
`fits` does not credit cached/idle bytes, and the pool's trim path (the only
thing that retires that charge) is gated on `--workspace_idle_ms` /
`--parameter_idle_ms`, which default to empty (disabled). Result: after a
small number of distinct deep sessions the logical budget permanently
rejects all deep work, and the stuck state of D1 becomes reachable from
ordinary traffic.

**D3 — no self-healing by default, and the flag that enables it only
partially works.** With `--workspace_idle_ms=15000` the same failure
**self-heals after one idle window** (registration returns to `ready` at the
same incarnation, and two further 4×124k rounds then succeed 8/8) — so the
re-activation path can work once the trim releases committed bytes. But the
steady state is still within ~0.5 GiB of the limit for this card, so the
registration failed again after the last deep round's warmup. The admission
gates, the retention policy (session-retained row demand is unbounded
relative to pool headroom), and the trim policy are not coordinated:
retention can always outgrow the headroom the budget needs.

## Suggested fixes (in priority order)

1. **D1:** on the warmup/activation path, treat `RESOURCE_EXHAUSTED`
   non-admission as deferrable (re-arm the warmup on the next pool activity /
   idle event, with a bounded retry window) instead of joining the status
   into the registration. Alternatively, cap the escalation: keep the
   registration READY with a degraded parameter phase and let request-path
   admission (which already defers) queue the work.
2. **D2:** either (a) let the text model's reclaimer shed session-retained
   row demand under admission pressure (the reclaimer hook exists; it
   currently only releases workspace), or (b) bound session-retained demand
   to pool headroom (`limit − weights − private_peak − workspace`), or (c)
   make `fits` credit trimmable committed bytes when the idle-trim policy is
   enabled.
3. **D3:** document (or flip the default of) the idle-trim flags for elastic
   deployments, and make the post-failure re-activation attempt independent
   of the trim event so recovery does not require the operator to know the
   flag.

## Measurements supporting this (window 2026-11-29, [gpu-host] GPU1)

- R1 (escalation ladder): plateau 27.57 GiB after 8×60k; 4×84k → 4/4 503 →
  FAILED; 10 min idle, 30/30 probes 503, zero pool movement, service request
  counter frozen (router-level rejection).
- 24 GiB variant: a *fresh* 4×124k is rejected at 0.19 GiB committed
  (`retained state leaves insufficient completion capacity`) — the logical
  budget fails before memory is touched; 28 GiB is the minimum for this
  workload, not a margin.
- 28 GiB + `--workspace_idle_ms=15000`: failure at 29.46 GiB committed →
  25 s idle → `ready` (same incarnation) → 4×124k 4/4 → trim (released 46 →
  78 GiB cumulative) → 4×124k 4/4 → failed again in quiet idle. Trim is the
  only observed recovery path.

Records: inkling `tools/c2/engine-probes/resid-20261129/NOTES.md`; raw
probe records on [gpu-host] `[user-home]/resid/` (`run2-20261129T034259Z`,
`run-retry-20261129T035638Z`, `run24-20261129T041300Z`,
`run-w3-20261129T042828Z`, `stuck-status.json`).

---

## Correction (2026-11-29)

The path in this report was stale: there is no `state_budget.c`. The admission check is
`loom_runtime_residency_fits` at `runtime/parameter/residency.c:1266`, reached through
`loom_runtime_residency_state_budget` at `:1208`, and its own comment at `:1207` states the defect
we are reporting — "Native allocator availability and idle slab caches are not scheduling inputs."

Checked against mainline (`5fbb30ba84`, `0.3.1.dev0`, no release): `runtime/parameter/residency.c`,
`activation.c`, `serve/server/registry.c` and `model_registration.c` have **zero diff** since
`v0.3.0`, so the defect is unfixed upstream. What mainline adds is observation — a read-only slab
query (`runtime/storage/backing_pages.c:742`), a `loom_runtime_slab_layout_t`
(`runtime/storage/statistics.h:70`) and `first_slab`/`slabs[]` on `/v1/observe`
(`serve/server/resources.c:138,210`) — which would let a window read the ratchet instead of
inferring it, and would have saved the ~45 minutes of A/B this investigation spent separating
"workspace trim" from "limit".
