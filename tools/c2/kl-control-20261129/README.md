# kl-control-20261129 — in-window negative control of the L2 KL instrument

**Status: PRE-REGISTERED 2026-11-29 (this file + `rules.json` are committed
BEFORE the first card invocation; `rules.json` sha is pinned in the driver
and the verdict script, so the pre-registration is tamper-evident).**

## Why

The docs/23 L2 gate's sensitivity is established only *historically*: the 4-bit
KV prescreen (2026-11-26) failed at 3.2x–3314x over calibration, and the
headp40 window (2026-11-28) passed at 0.42x. Nothing in either run proves the
instrument still **detects** a difference *inside a window*: the A-vs-A floor
is 0.0 even if an arm were mislabeled, an arm swapped, or a restore
contaminated — a 0.0 floor is compatible with a dead instrument. This window
adds one deliberately bad arm and pre-registers that it **MUST fail**. If it
passes, the instrument is broken and every KL verdict we have is suspect. That
is the point of the run.

## Design (copies headp40's discipline)

Three arms, per-arm production restore with hash verification, pre-registered
`rules.json`:

| arm | program | package | model | npz |
|---|---|---|---|---|
| A' | live `113c95b7…` (5,849,037 B; LEDGER-LIVE, normquant, deployed 2026-11-28) | A-seq (capture-patched) | `klctl-a-seq` | `build/kl-a1.npz` |
| B' | **BAD ARM** `9e5697d9…` (5,853,205 B) — headscale ×1.25 of A' | B-seq (capture-patched) | `klctl-b-seq` | `build/kl-b1.npz` |
| A'' | live `113c95b7…` again | A-seq (same package, re-deployed) | `klctl-a-seq` | `build/kl-a2.npz` |

Order (per the dispatch): A' capture → restore+verify → B' capture →
restore+verify → A'' capture → restore+verify → score → verdict.

Capture: the proven protocol — sequence service on :8405 (drop-in swap on
`loom-serve-gfx12`, production drop-in saved with sha sidecar), single
session, 512-token appends over the pinned corpus `/tmp/kl-entropy.txt`
(184,000 tokens, sha `030644e7…`), 360 rows, tokenizer
`a45fdc4e…`. Every card invocation is `timeout`-bounded (trap 29); an EXIT
trap restores production on every exit path and re-verifies program + prepare
sha + /v1/models + a real completion.

### The bad arm

**Not kv4 (recorded):** the dispatch's first preference was to reuse the 4-bit
KV (`kv4`) variant that failed the gate before. It is **not recoverable**:
kv4 was an offline *synthetic pre-screen only*
(`tools/c2/ablation/kv4_prescreen/prescreen_kv4.py`;
`kernel-autotune/RESULTS.md` §48: "Stage 2 (layout, packer, patcher) not
started") — no kv4 `.loom` was ever built, so there is nothing in the
reproduce chain to reuse. The dispatch's documented fallback is taken: the
minimal deliberate perturbation in the existing patcher style.

**headscale ×1.25** (`make_headscale.py`, text-exact, fail-closed, counted
substitutions, asserted counts): in all eight head kernels of the program —
`@g_head_mv_{,t4_,t8_,t16_}q8_p40` (live on `@llm_advance` / `@llm_verify` /
`@llm_dflash_propose`) plus the four unreferenced q8 siblings
`@g_head_mv_{,t4_,t8_,t16_}q8` — the per-row store of the raw head logit into
the logits buffer becomes a store of **1.25 × that logit**:

```
  %stored = scf.select %in_vocab, %total, %neg_inf : f32      →
  %ctl_c = scalar.constant 1.25 : f32
  %ctl_scaled = scalar.mulf %total, %ctl_c : f32
  %stored = scf.select %in_vocab, %ctl_scaled, %neg_inf : f32
```

Exactly 8 sites; any other count aborts before writing. Nothing else changes
(partial-max tracking, the capture kernel, prepare, weights: untouched).

**Why it must move the distribution.** The capture kernel (byte-identical in
both arms, asserted at build time) reads the logits buffer and applies the
tanh softcap `30·tanh(x/30)`. So the bad arm's captured row is exactly
`30·tanh(1.25·arctanh(a/30))` where `a` is the reference arm's captured row —
a fixed-temperature (1/1.25) sharpening of the model's own distribution.
argmax is invariant under a positive scale, so the pre-registered violation
is **kl_mean** (top-1 stays 100% by construction — recorded, not a surprise).

**Why 1.25, not the dispatch's suggested 1.02 (pre-computed, measured, not
estimated).** The transform above was applied to the *real* headp40-window
A' capture ([gpu-host] `[user-home]/headp40-deploy/build/kl-a1.npz`, 258,757,
277 B; captured from `13762314`, three deploys from live — headp40 p40 head
measured kl_mean 0.0011715 vs q8, then bit-exact swas32 + normquant) and
scored with the identical `bin/kl-arm.py` metric code:

| c | kl_mean | vs gate 0.00280 | disposition |
|---|---|---|---|
| 1.02 | **0.000301** | 0.11x (INSIDE) | **rejected** — the control would VOID for the wrong reason (probe too small), defeating the window |
| 1.10 | 0.007750 | 2.8x | viable, thin margin |
| **1.25** | **0.049813** | **17.8x** | **pre-registered factor** (p99 0.302208, max 0.372442, top-1 100%, top-5 1.0, RMS Δp 11.47%, non-finite 0/0) |
| 1.5 | 0.196004 | 70x | overkill, closer to numerical edge |

Caveat, recorded: that capture is from `13762314`, a proxy for live
`113c95b7`; the pre-computation is the margin analysis. The in-window capture
is the measurement.

## Pre-registered rules (pinned in `rules.json`, sha `53bee1fd…`)

Pass limits (the bad arm must FAIL these; headp40 anchors reused, per the
dispatch):

- `kl_mean ≤ 0.00280`
- `top-1 ≥ 99.7%`
- non-finite (vocab columns) `[0, 0]`
- (reference headp40 full set: p99 ≤ 0.0413, max ≤ 0.0813, top-5 ≥ 0.92,
  RMS Δp ≤ 1.71% — recorded for context, not the control rule)

Floor: A' vs A'' must be **bit-identical** (`kl_mean == 0.0` exactly,
`kl_max == 0.0`) — the pipeline is deterministic; a positive floor means the
instrument or a restore is contaminated.

**Control rule:** B' MUST violate the gate — `kl_mean > 0.00280` **and/or**
`top-1 < 99.7%`. Else the window is **VOID (CONTROL FAILED)**: the instrument
fails to detect a known distribution shift and **MUST be investigated before
any further KL verdict is trusted**.

Verdicts:

| verdict | condition | exit |
|---|---|---|
| `CONTROL_PASSED` | floor 0.0 **and** B' violated the gate | 0 |
| `CONTROL_FAILED_INSTRUMENT` | floor 0.0 but B' passed → instrument broken, window VOID | 2 |
| `FLOOR_CONTAMINATED` | floor > 0.0 → window VOID | 3 |
| `WINDOW_VOID` | driver abort (below) → captures not scored | 4 |

**VOID conditions (any of):** a capture fails (after the single allowed
retry); a restore hash mismatch (program or prepare sha ≠ live after
restore); a health probe unhealthy (empty models, capture probe no rows,
empty completion, probe `healthy: false`); the service 503s (any arm or
production); the window total exceeds 3600 s. On VOID: stop, restore,
verify, record `results/void.json`, report. **Do not retry a capture more
than once.**

Budgets: per-arm capture `timeout 180 s` (headp40 measured 110–111 s),
window total ≤ 3600 s, every card invocation timeout-bounded.

## Provenance (trap 32)

Both arms are compiled and served by the **identical** production load path
(same unit, same SDK 0.3.0 specialization, same capture patch asserted
byte-identical at build time and cross-checked against the proven e1dot4
A-seq package). The KL comparison is arm-vs-arm within one session, never
instrument-vs-service. The only code difference between arms is the
pre-registered ×1.25 scale in the eight head kernels. The setup compile gate
(pins SDK 0.3.0 `loom-compile`, `amdgpu-hsaco`) requires the four p40
head-kernel roots to produce **different** HSACOs for live vs bad — a no-op
patch would silently defeat the control, so the gate refuses a window where
the perturbation provably changes no code — and requires all eight patched
head kernels of the bad program to compile.

## Layout

- `rules.json` — the pre-registration (pinned)
- `make_headscale.py` — the bad-arm patcher (8 counted substitutions, fail-closed)
- `setup_klcontrol.sh` — [ci-host]→[gpu-host] staging + production pre-check + bad-arm build on the card + compile gate (no service changes)
- `run-control-window.sh` — the window driver (runs on [gpu-host])
- `score_and_verdict.py` — control verdict (rules sha-pinned)
- `runs/` (on [gpu-host]) — per-arm records: `preflight.json`, `arm-<a1|b1|a2>-{deploy,probe-pre,capture}.json`, `restore-<arm>.json`, `health-prod-<label>.json`, capture logs
- `results/` (on [gpu-host]) — `score-A1vsB1.json`, `score-A1vsA2.json`, `kl_verdict.json`, `void.json` (only on abort), `compile-gate.json`, `stage-manifest.json`

## Trap notes (2026-11-29, runs 1–3)

Three consecutive VOIDs before the first real arm; each root-caused on the
card, each fix committed. Recorded so the next seq window doesn't hit the
same walls:

**Run 1 — `not-ready`, root cause: the driver pointed the arm service's
`--model` at the raw model card instead of the deploy doc.** `deploy_arm`
substituted the production ExecStart's `--model=...` with the doc's
`model.path` (the card) instead of the doc file itself. The card has two
presets (`chat`, `sequence`) and no preset was pinned, so the loader
crash-looped with `card.c:226: INVALID_ARGUMENT; select a preset explicitly
(2 choices)`. headp40 substitutes the doc (`run-kl-window.sh:154`); the
porting slip. Fixed: the substitution now uses the doc, plus a fail-closed
assert that the arm ExecStart's `--model=` equals the deploy doc.

**The `.bak-nqprobe` red herring.** Run 1's crash was misattributed (by me,
in the first draft of this note) to two junk files the production package
carries — `model.json.bak-nqprobe`, `llm_config.json.bak-nqprobe` (normquant
probe leftovers, 2026-11-28). A "clean copy" test removed them *and* used
the doc, so it proved the doc, not the junk. With the junk quarantined,
run 3 still crashed identically on `--model=<card>` — junk was never the
cause (with `--model` pointed at a specific file the directory scan that
would see a second card does not happen). The junk is still quarantined by
the driver (four files per build → `$ROOT/quarantine/`, shas recorded in
`runs/junk-quarantine.json`) as defence in depth — a raw-card `--model` on a
package containing a second model card could be a future trap — but the
production package itself is not touched. Cleaning those two files out of
`[deploy-root]/Inkling-2-Mini-fp8kv` is recommended as a separate, deliberate
act.

**Run 1 (second bug) — empty run records.** `emit_rec` piped KEY=VALUE data
into `python3 -` whose stdin was owned by the heredoc script; the data was
silently dropped and every record came out `{}`. Records are now passed as
argv. (Measurement correctness was unaffected: captures are written by
kl-depth2.py itself; only the provenance records were empty.)

**Run 2 — driver pin check caught a missing staged tool** (`make_headscale.py`
not in `bin/`), pre-build, no card impact. Staging fixed.

Every abort exercised the restore trap: production drop-in reinstalled
(sha-verified against the pre-window backup), unit restarted, live program
hash + prepare hash + model count + completion all re-verified before the
VOID was marked. `archive-run1/` holds run 1's void record; runs 2–3 left
only the (empty, pre-argv-fix) run records archived alongside.

## Results

**Verdict: CONTROL_PASSED** (`results/kl_verdict.json`, exit 0).

| comparison | kl_mean | kl_p99 | kl_max | top-1 | top-5 overlap | rms_dp% | nonfinite |
|---|---|---|---|---|---|---|---|
| floor: A' vs A'' (re-capture) | **0.0** (bit-identical npz, sha `cc23abc2…` both) | 0.0 | 0.0 | 100.0% | 1.0 | 0.0 | 0/0 |
| bad arm: B' vs A' (x1.25 head-logit scale) | **0.04951** (17.68× the 0.00280 anchor) | 0.30421 | 0.37514 | 100.0% | 1.0 | 11.43 | 0/0 |

- Pre-computed margin analysis predicted kl_mean 0.049813 (proxy program
  13762314); the in-window measurement is 0.049511 — 0.6% off, the control
  landed exactly where the pre-registration said it would.
- The bad arm violated the gate via `kl_mean > 0.00280` (the pre-registered
  OR-condition; top-1 stayed 100% because a 1/1.25 temperature sharpening
  almost never flips an argmax at these positions — the margin analysis
  predicted exactly this).
- The floor is exactly 0.0: same package, full production restore in
  between, and the re-capture is byte-identical (deterministic pipeline).
  The instrument's in-window sensitivity is now proven, not just historical:
  a known distribution shift of known size is detected inside a window, with
  a zero floor — mislabeled-arm, swapped-arm, and restore-contamination
  failures would each show up as a non-zero floor or a passing bad arm.
- npz shas: A1 `cc23abc2…` (= A2), B1 `c23e14cd…` (360 rows each;
  scores in `results/score-A1vsB1.json`, `results/score-A1vsA2.json`).
- Every per-arm restore re-verified the live program sha
  `113c95b7adade…` + prepare `3a111c8a…` + models + real completion;
  production is live and verified at the end (window wall ≈ 8 min for the
  three arms).

**Post-hoc re-score (2026-11-29, after the captures):** the first scoring
pass crashed in `score_and_verdict.py` (it read the score records in a flat
shape — `kl_mean` top-level — but the pinned kl-arm.py writes them nested
under `metrics`, with `nonfinite_vocab` as `{ref, cand}`; headp40's scorer
read them correctly and documents the same nonfinite shape trap from its
2026-11-28 first run). The fix is format-parsing only: the pre-registered
`rules.json` (sha `53bee1fd…`, written before the first card invocation) is
untouched, the captures and score records are untouched, and the re-score
produces the verdict above. The scorer fix is pinned (driver `PIN_VERDICT`,
setup `PIN_RUNNER`) and committed.

## Friction

- **Unclear directions:** none — the task text specified the arms, the
discipline, and the control rule.
- **Surprising defaults:** none observed on the card this run; the two
window-breaking surprises were both in the driver (the `--model` porting
slip from headp40, and the `emit_rec` heredoc-stdin bug), both caught by
fail-closed checks and recorded in the trap notes above. The
`.bak-nqprobe` files in the production package are a latent trap for future
raw-card `--model` use; cleaning them out of
`[deploy-root]/Inkling-2-Mini-fp8kv` is a separate, deliberate act.
- **Missing tooling:** none new; headp40's scripts covered the window
discipline. (Minor: `kl-arm.py score`'s record shape is undocumented — the
scorer I ported guessed flat and crashed; a one-line note in kl-arm.py's
docstring or a `--help` example of the output schema would save the next
window the round trip.)
