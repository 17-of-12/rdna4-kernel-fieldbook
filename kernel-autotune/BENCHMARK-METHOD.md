# C2 — per-kernel measurement instrument for the Flash2 family

TODO.md chunk C2. The instrument scripts live in the untracked scratch dir `work/c2/` (copied to `[user-home]/c2/` on [gpu-host]); `kernel-autotune/`
results are produced by running it, not hand-typed.


## 0. Measurement invariant: the provider card's sampling, never greedy

Every measurement in this project uses the provider card settings and a fixed seed for
repeatability, **never `temperature: 0`**:

```
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "seed": 1234}
```

Reason: greedy decoding on this model degenerates into repetition attractors (recorded in
FP8-RESULTS Lesson 6 - temp 0 produced a x256 repeat), so a greedy number measures a regime the
deployment never runs. Reproducibility comes from the seed, not from argmax: at seed 1234 the same
prompt returns byte-identical output across repeats (verified on Qwen3.6-35B-A3B, 256-token runs).

This is not cosmetic. The sampling path also costs real throughput: on Inkling, decode is 83 tok/s at
temp 0 versus 69.5 at `top_k` 20 and 56.6 at `top_k` 50 (FP8-RESULTS Lesson 11). Any decode figure
recorded without its sampler stated is not comparable to anything, and the ledger's historical
"85.3 tok/s" was a greedy measurement.

All harnesses in `tools/` and `bin/` import `SAMPLING` from this rule. If you add a measurement script,
copy it from an existing one rather than writing a new payload by hand.

**Enforced (2026-11-27):** the two card-facing ladders used to violate or obscure this rule and are
now flag-driven:

- `c4_ladder.py` silently sent `temperature: 0.0` (seed 7) — a §0 violation. It now takes an explicit
  `--temperature` whose default is 1.0 per this rule, and REFUSES `--temperature 0` with a named error.
  **Every c4 number recorded before 2026-11-27 is a greedy-regime number and is NOT comparable to
  numbers recorded after that date** — any A/B that crosses the date must state that.
- `throughput_ladder.py`'s `SAMPLER` already complies; its program identity is now an explicit input
  (`--arm-program`, required) — see the fixture/program-identity section below.

Prefix-cache confound (recorded 2026-11-26, enforced 2026-11-27): the card's prefix cache serves
repeated prefills from cache, so a repeated run measures cached prefill, not this deployment's prefill.
`c4_ladder.py` now puts a unique per-run salt in every prompt and reads
`usage.prompt_tokens_details.cached_tokens` per session; a run with ANY non-zero `cached_tokens` is
refused (named `PREFIX_CACHE_REFUSED`, no summary written). Ledger rows record the salt and the
`cached_tokens` column so a future reviewer can see the confound was checked.

## 1. Fixture ↔ program identity (the §31 gate, enforced 2026-11-27)

A fixture directory encodes the program's geometry (split count, workgroup sizes, arena shapes); a
fixture generated for one program is invalid against another. That already cost a dropped timing
stage and a GPU page fault (RESULTS.md §31: the cS=64 swa fixture ran out of bounds on the cS=256
deployment). So:

- Every fixture directory carries `PROGRAM.sha256` INSIDE the directory (not a shared parent file —
  the P3 split-sweep dirs share a parent while recording six different programs). Format:
  `<64-hex sha256>  <basename>` (sha256sum format, as `ablation/sconvt16/fix_sc16.sha256`) or
  `UNKNOWN  <intended name>` when the generated-for program is unrecorded.
- Writers stamp it at the end of generation: `fixtures25.py` (3rd arg or `C25_PROGRAM`),
  `make_p3subsets.py` (3rd arg), `make_cmb.py` / `make_swa.py` / `make_cmb_live.py` (last arg or
  `C2_PROGRAM`), `gen_sc16_fixtures.py` (5th arg), `gen_cmb_bridge.py` (`--program`). No program given →
  `UNKNOWN`, never an invented hash.
- Readers refuse with a NAMED error before the card is touched: `measure_span.py` (gate 1b) and
  `run_c2.sh` (preflight) call `tools/c2/fixture_program.py --check`. Refusals:
  `FIXTURE_PROGRAM_MISSING` (no stamp), `FIXTURE_PROGRAM_FORMAT` (unparseable),
  `FIXTURE_PROGRAM_UNKNOWN` (stamp records UNKNOWN — refused for any timing run),
  `FIXTURE_PROGRAM_MISMATCH` (recorded hash ≠ program under test).
- `python3 tools/c2/fixture_program.py --selftest` exercises every refusal path offline.

Consequence for the next card window: the existing [gpu-host] fixture dirs
(`[user-home]/c2/fixtures`, `…/scratch/fixtures25`, `[user-home]/c25/fixtures25`, the
`swa_*` dirs) have NO stamp yet, so `run_c2.sh` / `measure_span.py` will refuse them until they are
backfilled — from the exact program they were generated for where that is known, `UNKNOWN` where it
is not (backfill is a one-liner per dir: `python3 fixture_program.py --write DIR --program PROG`).

## 2. Clock-state pin (GATE 1a, enforced 2026-11-27)

Device time is a function of the card's clock state. Two divergences already
cost measurements: the 2026-11-26 span sweep ran partly with the card in deep
sleep (15.92 vs 17.26 ms), and the 2026-11-24 C=256 baselines re-measure
−21% on 2026-11-27 with the card pinned to max clocks (RESULTS.md 43).
`measure_span.py` GATE 1a therefore fails closed BEFORE the card is touched:

- **sclk floor:** refuses (`CLOCK_STATE_LOW`) when the benchmark GPU's active
  GFX clock (resolved by unique id, not "first device") is below
  `--min-clock-mhz` (default 2095 MHz, the gfx1201 operating state), and
  refuses (`CLOCK_STATE_UNKNOWN`) when the clock or the power level is
  unreadable.
- **Force-level pin:** the card's `power_dpm_force_performance_level` (sysfs
  via unique id) must equal the window's declared pin — `--expect-force-level
  LEVEL`, or a `--pins` file that records
  `power_dpm_force_performance_level`. A mismatch REFUSES
  (`CLOCK_STATE_FORCE_MISMATCH`); it is a hard stop, not a warning. A window
  that declares no pin runs, but its numbers are comparable only within the
  run. Windows on this card pass `--expect-force-level high` (the card is
  pinned to max clocks).
- **Provenance:** every run records `clock_state` (active sclk/mclk, floor,
  live force level, declared pin, source) in `provenance.json`.
- **Same-day pairing:** a run compared against a stored reference must carry a
  base arm from the same session (`--require-same-session-base DIR`,
  `C25_SESSION`); device time is not cross-day comparable.
- **Cross-day rule:** a stored device time may be compared against a new run
  only if both `clock_state` blocks agree (force level + sclk/mclk). Until the
  pre-2026-11-27 references are re-measured in a pinned session (flagged in
  RESULTS.md 26.2), treat every absolute device time from before that date as
  session-local.

`python3 measure_span.py --selftest` exercises every refusal path offline
(temp dirs + a synthesized rocm-smi transcript; no card, no network).

## What it measures

For each Flash2 kernel variant × depth × token-count shape, one dispatch per
measurement unit:

- **p50 ns/launch** — `loom-benchmark --measure=dispatch_complete`,
  `measurement.operation_timing_ns` = host-wall queue-completion time normalized per
  logical operation (one kernel launch). Batches of 64 serialized dispatches,
  rotated binding sets; stops when the p90/p50 spread is stable.
- **derived GB/s** — two byte counts per launch (one layer, 8 KV heads × 128 dims ×
  2 B × K+V = 4096 B per key position):
  - `logical GB`: the total KV bytes the launch demands (ts2: each owner tile reads
    keys 0..pos_last; partial: each listed block reads keys 0..pos_hi, zero-staging
    the dead part). This is the read-amplification-inclusive demand.
  - `union GB`: the unique key span (max pos_last + 1) × 4096 — the HBM lower bound
    if caching were perfect.
  - `amp x` = logical/union — the KV read amplification.
- The table is emitted as `table.md` (markdown) and `table.tsv` in the run dir.

## Shapes

| family | tokens | positions | notes |
|---|---|---|---|
| dec  | 16 | ctx-16 .. ctx-1 | one aligned tile, 16 query tokens, all live |
| pre  | 2048 | ctx-2048 .. ctx-1 | 128 aligned tiles, 64 paired owner tiles (32 tokens each) |
| par  | 32 | ctx-2001..ctx-1986 (off 15) and ctx-1001..ctx-986 (off 7) | ts2 list empty; partial list = 4 head/tail blocks, entries [0,1,16,25] |

Depths: 8192, 32768, 65536, 98304, 131072, 184000 (decode + prefill);
2048, 8192, 32768 (partial; 2048 doubles as the decode/prefill-diagonal correctness
depth). `dec8208` is an extra correctness-only decode depth (pos_a ≡ 0 mod 32 — the
first_slot owner path — with +300 sinks to exercise the sink-dominates limit).

## Fixtures (`fixtures.py`, run on [gpu-host] with system python3/numpy)

- One shared f16 KV arena per depth: `2·ctx·1024` f16 = K plane then V plane,
  2048 B per position, identity page map.
- `orig` (paged-KV map): 40-byte row record (i64 word 4 = page-map origin, bytes 40)
  + `[blocks]` i32 identity map. Total `10 + ceil(ctx/16)` i32.
- q ~ 6·N(0,1) f32 (sharp scores, as production decode runs), r ~ 0.3·N(0,1) f32,
  rel_bias ~ 0.1·N(0,1) f32 (1024×16), sinks ~ N(0,1) f32 (or 300 for the dominates
  case), gate ~ N(0,1) f32.
- Deterministic: `np.random.default_rng(20260212)`, fixed draw order (rel_bias, then
  per-depth arena, then per-shape inputs in the documented loop order). Re-running
  reproduces byte-identical fixtures.
- Reference outputs: f64 online softmax (4096-key chunks) with the kernel's exact
  numeric contract: f16 Q, f16 r, f32 scores, `× 0.08838834764831843`, rel-bias only
  for 0 ≤ dist < 1024, causal mask −3e38, `l` initialized to 1 (the sink weight),
  sigmoid gate on `o/l`. Saved f32.

## Correctness oracle

`check.case` records launch the real kernel roots
(`g_ink_attention_flash2_ts2_rdna4`, `g_ink_attention_flash2_partial_rdna4`) with the
real 15-argument ABI and `check.expect.approximate` atol=rtol=0.008 (0.004 for the
small pre2048/par2048 shapes). Tolerance basis:
the kernel matches the f64 oracle to ≤ 6e-5 at depth 8192 (f16 P/WMMMA rounding);
the atol absorbs f16 Q/r truncation at the 184k-depth sharp-score tail.

Cross-validation of the oracle itself:
- vs an independent per-key f64 brute force (depth 64): max 5.96e-8
- vs an independent chunked vectorized online (depth 2048): max 7.4e-8 (f32 rounding)

## Module build (`build_module.py`) — kbench pattern, no linking

`loom-link` cannot resolve target-scoped `kernel.def target(@rdna4)` symbols from
check cases (SYMBOL/002 "referenced but not defined", with or without `--target`).
The R9700 kbench suites solve this by building a self-contained module, and so do we:

```
module.loom = program target header (verbatim)
            + helper closure (g_kv_offset, g_tile_adjacent, g_tile_uniform — verbatim)
            + the two rdna4 kernels (verbatim from the program text)
            + checks.loom (check.cases + check.benchmarks)
```

The extracted kernel bodies must sha256-match `tools/kernels/` (the audit copies):

| kernel | sha256 |
|---|---|
| g_ink_attention_flash2_ts2_rdna4 | e7ce63eff482e9f909203026a7f3e0c57ceecee0b0bb74c44a5550a16a9ed647 |
| g_ink_attention_flash2_partial_rdna4 | db84d7927010c7325e9366524969f3027555b3cc564d3e7e603a334b76e4a24f |

The driver re-verifies both hashes on every run. The program text comes from
`work/llm.new.loom` (f16, sha256 10d92c99…) **copied** to `[user-home]/c2/scratch/`
on [gpu-host] — the package under `[deploy-root]/Inkling-2-Mini-fp8kv` is hardlinked and is
never opened for writing.

## Driver (`run_c2.sh`, runs on [gpu-host] as austinsr)

```
preflight (service 200, inputs present)
→ POST /v1/models/drain {model: inkling-fp8-4x192k}; wait for held/tokenizer = 0
→ sudo systemctl stop loom-serve-gfx12
→ build_module.py (+ kernel sha check)
→ loom-test @c2_{dec8192,dec8208,dec184000,pre2048,pre8192,par2048}
→ loom-benchmark @c2bm_{dec,pre}×{8192..184000} + @c2bm_par×{2048,8192,32768}
     --measure=dispatch_complete --batch-size=64
→ make_table.py (kernel × depth × tokens: p50 ns, logical GB, GB/s, union GB, GB/s, amp)
→ sudo systemctl start loom-serve-gfx12; wait for HTTP 200
```

An `ERR` trap restores the service on any failure; the final 200 check is mandatory.
Device: `amdgpu://GPU-df296ae94fa9916a` (the idle R9700). Results land in
`[user-home]/c2/results/<timestamp>/`.

## Files

Canonical doc: this file (`kernel-autotune/BENCHMARK-METHOD.md`). Instrument scripts in the
untracked scratch dir `work/c2/` (and mirrored at `[user-home]/c2/` on [gpu-host]):

- `fixtures.py` — fixture + oracle generator ([gpu-host])
- `gen_checks.py` — emits `checks.loom` (17 check.case + 17 check.benchmark, one pair per shape)
- `build_module.py` — self-contained module builder (verbatim extraction + sha)
- `run_c2.sh` — driver (drain/stop → measure → restore/verify)
- `run_repro.sh` — 5× reproducibility sweep (TODO 2.4)
- `make_table.py` — results table + KV byte accounting

Raw results: `[user-home]/c2/results/<timestamp>/` on [gpu-host] (per-shape `bm_*.json`,
per-case `test_*.log`, `build.log`, `table.md`).

## Profiling: device-level dispatch timing (added 2026-11-23)

`--profile-final-batch=true` with `--batch-size=1 --input-ring-count=1` yields per-dispatch **device**
timestamps in the `profile_replay` row (`dispatch_timing.dispatch_distribution.duration_ns`). This is
the authoritative per-kernel number; `operation_timing_ns` is host wall clock and agrees within a few
percent. IRPF bundles land in `--profile-artifacts-dir` and can also be opened in ROCprofGUI.

Counters (`--profile-data=counter-ranges`) are unsupported on this device (families 0x400). Do not
budget work that assumes PMC access.
