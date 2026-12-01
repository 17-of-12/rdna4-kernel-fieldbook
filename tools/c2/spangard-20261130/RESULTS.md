# SpanGuard (spangard-20261130) — results

Status: **PASS — kernel lanes** (emulator 2026-11-30, on-card 2026-12-01). The
refutation, the fix's routing, and its output correctness are proven. The
P1 *service* lane (deploying the patched program and soaking it) is **infeasible
on this runtime**: the portable command scheduler rejects a command-stream
metadata read (`view.load`), measured on both guard formulations — see the
Card window section. No deployment of the patched program was made or left
in place.

## The defect

The live program `113c95b7…` dispatches the L1 fast body
(`g_ink_attn_split_span_l1`, one token per span) at 16 sites (8 in
`llm_advance`, 8 in `llm_verify`) under the guard

    %one_per_span_N = index.cmp eq, %t, %spans : index

`%t` is the total active-token count, `%spans` the span-slot count. That is a
count proxy, not the per-span length the L1 promotion checklist
(`kernel-autotune/L1-PROMOTION-CHECKLIST.md`, section 1) requires.
`WaveTheorem/Campaign/SpanGuard.lean` (O4) refutes it: two spans holding
`[2, 0]` tokens have `t = 2 = spans`, the proxy passes, and the fast body
silently skips the second token of span 0.

## The fix

`tools/c2/ablation/make_guard_len.py` — text-exact, fail-closed, pinned to
the live program. At each of the 16 sites it replaces the proxy predicate
with a command-stream loop over the span-metadata buffer both commands
already receive: `all(len(s) == 1 for s in active_spans)`, where the active
span count is `i32[0]` of the same `g_gdn_span` metadata packet the kernels
parse (field 0 of each 9xi32 packet at offset 16). No kernel changes.

    live    sha256 113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
            (5,849,037 B, normquant program)
    patched sha256 c3dbc93abd5164b325e1768d3be710099ccbd3cff20d8c7fcf6bde698fa499ad
            (5,850,017 B; 16 sites rewritten, 0 proxy lines left)

`llm.spangard.loom` in this directory is a local copy of the patched
program (untracked, gitignored, regenerable via the patcher).

## Verification design

Three artifacts, all in this directory:

1. **`guard_kernel.loom`** — kernel-ification of the patched guard for
   device read-back: the scf.for guard body is byte-verbatim the
   command-stream guard; a 2xi32 write-back records both decisions
   (`decision[0]` = new guard, `decision[1]` = the old `t == spans` proxy)
   so one run yields both routing choices. Compiled to
   `hsaco/guard.hsaco` (sha256 `0f5c9ef7…`).
2. **`gen_matrix.py`** — the 15-run input matrix (deterministic, seed
   `0x5A5E1C0DE`; shared inputs + per-run bridge workdirs + manifest with
   all input/hsaco hashes).
3. **`oracle.py`** — f64 reference of both span kernels (per-chunk closed
   form: `m = max`, `l = sum exp(s-m)`, `a = sum v·exp(s-m)`), a naive
   line-by-line IR mirror cross-checked against it at 1e-9
   (`--selftest`), and the gate. Tolerances: pm exact for the
   `-3.40282347e+38` fill, else 1e-3 abs; pl 2e-3 rel (1e-6 for 0);
   po 2e-3 rel per element — ~1e6x looser than the defect signal (the
   `0x37373737` fill, ~9.3e-6).

`run_matrix.sh` drives the whole loop: HSACO build (hash-pinned cache) →
matrix → 15 bridge runs (`loom-bridge/run_bridge.sh`, rocjitsu emulator,
preset `gfx1201_r9700`) → oracle gate. Wall time ≈ 26 s.

### Matrix and pre-registered expectations

| cfg | spans | count | lengths       | t | new guard | old proxy | routed body          |
|-----|-------|-------|---------------|---|-----------|-----------|----------------------|
| A   | 2     | 1     | [2, 0]        | 2 | 0         | **1**     | general              |
| B   | 2     | 1     | [1, 0]        | 1 | 0         | 0         | general              |
| C   | 4     | 4     | [1, 2, 4, 16] | 23| 0         | 0         | general              |
| D   | 4     | 4     | [1, 1, 1, 1]  | 4 | 1         | 1         | l1                   |
| E   | 2     | 2     | [1, 1]        | 2 | 1         | 1         | l1                   |
| F   | 4     | 3     | [2, 1, 1, 0]  | 4 | 0         | **1**     | general              |

A and F are the two misroute refutations (the proxy says L1, the metadata
says a span holds two tokens). D/E are the L1-positive controls; B/C are
agreeing-negative controls (C with a 16-token span also stresses the
multi-group general path).

Each config runs: (1) the decision kernel (both guards, device), (2) the
body the **new** guard routes to, (3) for A/F only, the counterfactual
body the **old** proxy routes to. D-neg: config D with one q element
perturbed by +0.5 (f32 flat index 308 = tok 0, head 2, dim 52) — the gate
must be input-sensitive.

## Results (full run, `gate-results.json`)

| run | new | old | body ok | max_dev | cf-L1 ok | cf n_stale |
|-----|-----|-----|---------|---------|----------|------------|
| A   | 0   | 1   | true    | 3.6e-07 | true     | **12288**  |
| B   | 0   | 0   | true    | 3.6e-07 | —        | —          |
| C   | 0   | 0   | true    | 4.5e-07 | —        | —          |
| D   | 1   | 1   | true    | 5.3e-07 | —        | —          |
| E   | 1   | 1   | true    | 4.3e-07 | —        | —          |
| F   | 0   | 1   | true    | 5.1e-07 | true     | **12288**  |
| D-neg |   |     | true    | 5.3e-07 | passes own ref, differs from clean, fails clean ref | |

All 15 device runs completed (`harness: ok`); gate **PASS** (rc 0).

Reading:

- The device guard kernel returns the pre-registered decision on all six
  configs; the old proxy is refuted on A and F exactly as
  `SpanGuard.lean` predicts.
- The routed body reproduces the f64 reference within f32 rounding
  (max_dev ≤ 5.3e-07) on every config; untouched buffer regions stay at
  the `0x37` fill; zero stale rows.
- The counterfactual (old routing → L1) computes its own region
  correctly but leaves **12288** rows at the fill value — the second
  token of each misrouted span is never computed. That is the defect,
  observed on the device, not just in the proof.
- D-neg passes its own (perturbed) reference and fails the clean
  reference: the gate is not a constant pass.

## Reproduce

    cd tools/c2/spangard-20261130
    bash run_matrix.sh            # ~26 s, needs QUAL=[user-home]/rocjitsu-[ci-host]
    python3 oracle.py --selftest  # reference cross-check

## What this does NOT claim

- No performance measurement of the guard (16 dispatch sites, each now
  looping over the span metadata instead of one index compare). Whether
  the cost is measurable at dispatch granularity is a GPU-lane question
  and was not measured here.
- No deployment. The patched program is verified here by the patcher's
  text-exact rewrite + this device matrix; serving it is a [gpu-host]/GPU
  lane decision with the normal deployment ledger steps.
- The emulator is the rocjitsu gfx1201 preset, not silicon; bit-exact
  e4m3/f32 semantics were assumed from the kernel IR and confirmed by the
  ≤5.3e-07 agreement with the f64 reference.

## Card window (2026-11-30 19:24 → 2026-12-01, [gpu-host] gfx12, host-driven)

The on-card validation the emulator cannot give: real silicon dispatch
signatures (HAL timestamps), the stale-write signature, the mixed-case
output comparison, and the P0 service/soak baseline. Runner: `card/` (host
window driver over ssh, trap-guarded restore after every arm, per-case
timeouts). Verdict: **R1 PASS, R2 PASS (kernel level), R3 PASS (P0
baseline); P1 service surface SKIPPED — infeasible on this runtime** (below).

### R1 — routing, on silicon (10 modules, 4 shapes, pre-registered)

All 10 on-card decisions match the pre-registered table: P0 = [1,1,1,1]
(the old count proxy; S1 and S5 are the misroute) and P1 = [0,1,1,0,0,1]
(the new per-span-length guard; S1, S4, S5 route to the general body).
All 10 walk plans are exact: 8 span-family launches at the routed body
(general for P1_S1/S4/S5, L1 elsewhere), the other body absent. All 10
chain cases executed on silicon: 8 dispatches of the routed body, 2 meta
profiles each, other body absent. (P0×S1 and P0×S5 show the defect's L1
routing as pre-registered; P1×S1/S4/S5 show the fix's general routing.)

### R2 — outputs, on silicon

- **(a) ≡ (b), the pre-registered mixed-case comparison:** P1_S1 gen
  write-back ≡ P0_S1 gen write-back **bitwise** on pm, pl, po
  (`[True, True, True]`) — the patched program, routed to the general
  body on the mixed `[2,0]` case, produces exactly the outputs the
  unpatched program produces through the same general path.
- **(c) stale signature:** P0 L1 on the mixed case leaves the token-1
  region at pre-fill, **6144/6144** rows per buffer (pm, pl) — the exact
  pre-registered count; the written mask (token 0) agrees with the f64
  oracle within rounding.
- **Oracle gates:** all 20 (module × shape × kernel) pairs within
  `max_abs_diff ≤ 9.54e-07`, **0 violations**; untouched regions stay at
  the pre-fill exactly.
- **Chain write-backs:** all 10 bit-exact against the routed body's
  zero-input expectation (the card's chain case pre-fills zero; the
  emulator-matrix fixture's 0x37 pre-fill is remapped to the card's
  zero in the stale region only — the written region is untouched).

### R3 — soak, P0 baseline (service lane, live program)

- 4×170k round: **4/4 sessions, no refusal, 129.58 tok/s** aggregate
  decode, registration `ready`. This is the only arm in this window whose
  recorded shape, label and depth agree.

**Correction (2026-12-01, after re-reading the artifacts).** This bullet
previously read that 4×184k "deterministically reg-fails ... memory ceiling
`committed≈26–27 / 28` GiB — measured 4×". Three things in that sentence need
separating, because the artifacts support the middle one and not the others:

  - **Not a registration-time refusal.** `card-results/soak-p0-184k-retest.json`
    records `refusal_reason: "ladder summary missing: .../ladder.json"` — the
    harness reported a missing summary as a refusal. The ladder's own stdout
    shows what happened first: `RemoteDisconnected: Remote end closed connection
    without response`, then `no decode measurement`. The requests are dropped
    mid-flight; nothing is refused at registration.
  - **The round does end in a failed service, so memory is not cleared.** The
    heal trace is unambiguous: `full-post` registration `failed`, `committed
    26.25`, `cached 21.41`, **`peak 26.80` of `limit 28.00`**, twelve heal probes
    over 240 s all `failed`, `no self-heal -> restart`, then `recover`/`final`
    `ready` with `committed 0.31`. So the process (or its allocator) does fail
    under a 4×184k round at ~26.8/28 GiB and does not recover without a restart.
    What these arms cannot separate is *whether* the pool ceiling is the cause
    rather than a correlated fact.
  - **The arms are mislabelled against the depths they ran**, which is what makes
    the surrounding conclusion unsafe. `soak_round.sh` takes the label as free
    text beside the depth and the driver passes `p0 124k-a 184000` and
    `p0 190k-a 281000`; the ladder's own `(target depth ...)` header confirms it.
    There is **no 190k run and no 124k run in this window** — the "4×190k probe,
    161.74 tok/s" above ran at depth 281000 and fed ~190k prompt tokens per
    stream (760,016 over 4), so the truncation it hit is itself unexplained.

Retracted: "deterministically reg-fails at registration", and the claim that this
window establishes 170k as a binding floor — the only arm whose label, depth and
depth-header agree is 4×170k (4/4, ready, 129.58 tok/s). Open: the 184k
disconnect/failure mechanism, and why the 281000 arm truncated to ~190k.
Unaffected: the published capacity figures in lean-kernel
`docs/34-DEPLOYMENT-LEDGER.md` (4×190,003 at 126.54 tok/s, `committed 26.57 / 28
GiB`), which come from the **2026-11-29** soak whose records agree with their
labels.

Mechanism fixed, so this cannot recur quietly: `scripts/soak_round.sh` now
refuses when the label's `<n>k` disagrees with the depth by more than 1 %
(verified: refuses `124k-a 184000` and `190k-a 281000`, accepts `190k-a
190000`), writes its summary atomically so a crash cannot leave a truncated
record, and labels a missing ladder summary `status: harness-incomplete` with
`refusal: false` instead of reporting it as a service refusal.
- 4×190k probe: **4/4 sessions, 161.74 tok/s, registration `ready`**
  (probe mode: terminal failure is by design; recorded).
- P0 service lane (S/M2/M3/C4 sets): all 8 sessions http 200, no errors.
  No pre-registered discriminating epoch (`decode_rows=2/3/4` with the
  `[2,0]`-style token/accept pattern) fired under the draft2 doc's epoch
  counter semantics, so per the pre-registration the sets are recorded as
  run and the defect evidence rests on the kernel-level (c) signature above.
- P1 170k/190k rounds: **SKIPPED** — no P1 service arm exists (below).

### P1 service lane — infeasible on this runtime (measured)

Two guard formulations were built (text-exact, fail-closed, pinned to the
live program), deployed through the trap-guarded variant lane, and both
failed at the first chat completion:

| program | guard form | sha256 | outcome (measured) |
|---|---|---|---|
| v1 | `scf.for` + `view.load` over the span metadata (16 sites) | `c3dbc93a…` | service came up, `/v1/models` empty; completion **503**, body: `source operation \`view.load\` is not representable in a portable command schedule` (`loom_route_error`) |
| v2 | straight-line `view.load`, no loop (16 sites) | `de234b07…` | service came up, model registered; first completion **503** (same failure class) |

Re-verification of the production command bodies against the live bundle
(`113c95b7…`): `@llm_advance` (15,762 body lines) and `@llm_verify`
(15,025) contain **zero** `view.load` / `view.store` / `buffer.view` /
`scf.for` — the portable command domain is a pure static launch schedule
(conditional `scf.if` on uniform/constant values plus launches only).
The guard requires reading the span metadata *from device memory inside
the command stream* (the metadata is written by an earlier launch in the
same epoch). That operation is not representable in the portable command
schedule — op-level, not shape- or loop-qualified — so no
command-stream formulation (loop, straight-line, or constant-shape view)
can execute on this runtime. A v3 constant-shape view was therefore never
built for deployment: it is the same rejected op. The guard is expressible
only as a device-side kernel (the `guard_kernel.loom` lane, which is how
the emulator matrix and the on-card decision cases ran it).

Consequences, recorded as skips rather than failures:

- **R2_service / R2_service_identical:** no P1 service arm exists; the
  S-set P0-vs-P1 text parity cannot be run.
- **R3 P1 170k-a/170k-b/190k-b:** no P1 service arm exists.
- **R2_kl:** the lane is an A/B (P0-capture vs P1-capture); the
  P1-capture arm is infeasible under the same constraint, so the
  pre-registered band has no meaning without the pair. The emulator
  matrix already established P0/P1 output identity on the all-one
  layouts.

### Final card state (restore discipline)

P0 program serving; drop-in byte-identical to the saved production
drop-in (diff-verified); production bundle sha-verified untouched
(`113c95b7…`); a real chat completion after the last arm; no variant
state left — the variant package (`pkg-p1`) was deleted at window end.
Evidence: `card/card-results/` (host copy: 40 instrument cases + 2 meta
profiles each, fixtures, svc/soak/state records), `card/analysis.json`
(analyzer: R1/R2/R3 verdicts, skips, 0 failed checks).

Reproduce the analysis:

    cd tools/c2/spangard-20261130/card
    python3 analyze.py --root card-results --fx card-results/modules-fx \
        --walks walks --out analysis.json
