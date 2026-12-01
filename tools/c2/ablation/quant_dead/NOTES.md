# g_quant_q8 32-lane grid + dead-code removal — kernel-queue 4, 6, 7

Status 2026-11-25: **built, pinned, emulator-equivalence-verified; not deployed,
not timed on hardware.** Two independent cleanups in one variant package, each
regenerable from the deployed program by a fail-closed text patcher:

1. **`qgrid32`** (queue candidate 4): `g_quant_q8`'s workgroup is 64 lanes —
   two gfx1201 wavefronts — for a kernel whose per-lane unit of work is one
   32-element group. At the deployed width (2304 → 72 groups) every row's
   second workgroup is 8/64 lanes busy and its second wave is 24/32: **43.75%
   of launched lanes do no work**. The patch moves the kernel to a 32-lane
   workgroup (one wavefront) with `wgs = ceil(groups/32)`.
2. **`deadcode`** (queue candidates 6/7): the shipped module contains
   **96 `scf.if %gemm` blocks nested inside the `else` of the same predicate**
   (constant-false there; first at line 53607 of the deployed program) and
   **19 kernels with no launch and no remaining reference** (the 18 from
   `docs/20` of lean-kernel, regenerated 2026-11-25, plus
   `g_mv_f32_k2304_t4`, orphaned by the flattening itself).

Combined: **`quantdead`**.

## The changes (verbatim diffs)

- `qgrid32.diff` — 7 source lines, all in the `g_quant_q8` def (deployed
  program line 708): the launch config `workgroup_size(%c64)` →
  `workgroup_size(%c32)` with `wgs = (groups + 31) / 32` instead of
  `(groups + 63) / 64`, and the body's lane assumption
  `range(%lane_id, 0, 63)` → `range(%lane_id, 0, 31)` with
  `%gbase = wg * 32` instead of `wg * 64`. **The per-lane group map
  `gi = gbase + lane` and the `scf.if %ok` (i.e. `gi < groups`) store guard
  are unchanged.**
- `deadcode.diff` — 4,144 changed lines: 96 five-line dead blocks
  (`scf.if %gemm { launch @g_mv_f32_k2304_t4 … launch @g_mv_q8…_pair_t16 …
  launch @g_f32_store … } else { launch @g_mv_f32_k2304_t4_r1 … }` — the
  `if` branch is unreachable because the enclosing `else` already negates
  `%gemm`) flattened to their one-line `_r1` launch, and 19 whole `kernel.def`
  blocks removed.
- `quantdead.diff` — the union.

| variant | sha256 | bytes | lines |
|---|---|---:|---:|
| base (deployed `guarded.loom`) | `3037bff8d13c88a2…` | 6,054,850 | 86,733 |
| `llm.qgrid32.loom` | `3670a22c18c1791d…` | 6,054,780 | 86,731 |
| `llm.deadcode.loom` | `eeccd320db297a5b…` | 5,809,112 | 82,589 |
| `llm.quantdead.loom` | `0cd849eae0ee4e8d…` | 5,809,042 | 82,587 |

Reproducible: `./tools/c2/reproduce_program.sh <outdir> {qgrid32,deadcode,
quantdead}` (hash-pinned; the default invocation still yields `3037bff8…`).
Patcher: `tools/c2/ablation/make_quant_dead.py` (text-exact, deployed-sha
pinned, fail-closed, `--selftest`).

## Why the 32-lane grid is equivalent

`g_quant_q8(rows, width, x, xq)`: each workitem quantizes one 32-element
group of one row (`xq` = per-group 32 q8 codes + `(d, sum)` f32 meta,
`d = f16(amax/127)`, the `amax == 0` group is forced to all-zero codes by an
`nz` select). The group owned by workitem `(wg, lane)` is
`gi = wg·W + lane` with `W` the workgroup size; the store is guarded by
`gi < groups`.

- **Same stores, both shapes.** For any `groups = width/32`, workitems with
  `gi < groups` are exactly `gi = 0…groups-1` in both `W = 64` and `W = 32`;
  each such `gi` is owned by exactly one workitem (the maps are
  bijective onto `[0, groups)`). Workitems with `gi ≥ groups` store nothing
  (the `%ok` guard). The kernel is a pure function of `(rows, width, x)`
  with per-byte single-writer ownership, so the `xq` bytes are determined by
  the set of stored `gi` — identical for both grids.
- **The partial workgroup is the same partial work.** `W = 64`:
  `ceil(groups/64)` workgroups of 2 waves, the last workgroup's second wave
  fully or partly masked. `W = 32`: `ceil(groups/32)` one-wave workgroups,
  the last one masked. Same masked work, different decomposition.
- **The assumptions stay true.** `range(%lane_id, 0, 31)` holds under
  `workgroup_size(32)`; every other body line is untouched, so the proofs
  (`rows ∈ [1,8192]`, `width ∈ [32, 262144] multiple_of 32`, …) are the same.

## Equivalence evidence (Rocjitsu emulator bridge)

Bridge: lean-kernel `scripts/rocjitsu-qual/loom-bridge/run_quant_dead.sh`
(driver) + `gen_q8_inputs.py` (inputs) on `loom-compile → HSACO →`
Rocjitsu-[ci-host]. Four programs, per shape: base 64-lane, dead 64-lane (same
grid as base), new 32-lane, and (shape s1 only) quantdead 32-lane. Inputs
are deterministic splitmix64 f32 in `[-2, 2)`, byte-identical across all
workdirs (gate-checked), with four crafted groups in row 0: all-zero
(`amax == 0` → `d = 0`, the NaN-select path), all-`1e-6` (`d` underflows to
0 in f16), one-`4096` + tiny rest (single-element amax), all-`-4096`.

Gates, all **PASS** (records below):

- **A** — `HSACO(deadcode) == HSACO(base)` byte-identical
  (13,264 B each, same sha256).
- **B** — `HSACO(quantdead) == HSACO(qgrid32)` byte-identical.
- **C** — per shape, `xq` of the dead variant byte-identical to base's
  (same grid; dead code unobservable).
- **D** — per shape, `xq` of the 32-lane variant byte-identical to base's.
- **E** — s1, `xq` of the combined variant byte-identical to base's.

Shapes: s1 `8×2304` (72 groups, the deployed width — both grids have a tail
workgroup), s2 `4×1024` (32 groups — exactly one 32-lane workgroup per row),
s3 `8×1152` (36 groups — tail in both grids), s4 `2×2048` (64 groups —
exactly one 64-lane workgroup per row; the parity shape where the old grid
had zero idle lanes).

Measured counters (host-sim wave accounting; `wall_seconds_host_sim` is
**not** a performance signal — the emulator has no latency model):

| shape | side | workgroups | waves/wg | waves | wave_instructions | idle-lane fraction |
|---|---|---:|---:|---:|---:|---:|
| s1 (72 g) | base | 16 | 2 | 32 | 28,832 | 43.75% |
| s1 | dead | 16 | 2 | 32 | 28,832 | 43.75% |
| s1 | new | 24 | 1 | 24 | 28,704 | 25.00% |
| s1 | quantdead | 24 | 1 | 24 | 28,704 | 25.00% |
| s2 (32 g) | base | 4 | 2 | 8 | 4,848 | 50.00% |
| s2 | new | 4 | 1 | 4 | 4,784 | 0.00% |
| s3 (36 g) | base | 8 | 2 | 16 | 19,136 | 43.75% |
| s3 | new | 16 | 1 | 16 | 19,136 | 43.75% |
| s4 (64 g) | base | 2 | 2 | 4 | 4,784 | 0.00% |
| s4 | new | 4 | 1 | 4 | 4,784 | 0.00% |

Honest reading: the wave *count* drops (s1 −25%, s2 −50%, s3/s4 flat) and
the idle-lane structure disappears at s1/s2, but the 32-lane workgroup
retires more instructions per wave (1,196 vs 901 at s1), so total
wave_instructions is nearly flat (−0.4% at s1). The gain is in wave
placement, not instruction count — and on 32 CUs the base grid already
fills exactly one wave per CU at s1. Whether the repackaged waves land
better on hardware is a timing question, like the SWA z-extent campaign.

## Dead-code evidence (full launched-kernel HSACO matrix)

Every one of the 153 kernels launched somewhere in the base program was
compiled standalone from base and deadcode (each on its own native target:
`amdgpu:gfx1201`, or `amdgpu:gfx1100` for the 15 `target(@rdna3)`-authored
kernels) and compared:

- **139/152** common kernels: **HSACO byte-identical** base vs deadcode.
- **13/152**: fail to compile standalone on **both** sides with the same
  error code — a single-root artifact, not a program difference:
  `SUBRANGE/009` ×4 (bounds proofs that only hold in the full-program
  context: `g_ink_concat_rms{,_lv}`, `g_ink_rms_norm_plane{,_lv}`) and
  `TARGET/005` ×9 (`g_ink_sconv*` family).
- **Launch-set difference is exactly `{g_mv_f32_k2304_t4}`** (153 → 152):
  that kernel's only launch sites are the 96 dead nested-if branches
  (base lines 53608 et seq.), which the flattening removes along with the
  blocks; its def is the 19th removed kernel. Nothing else moved.
- The 19 removed defs include one (`g_f32_values`) referenced only by other
  removed dead kernels — accounted per-name by the patcher.

## Records

All under `lean-kernel/scripts/rocjitsu-qual/artifacts/loom-bridge/`:

- `quant_dead_diff.json` — the gates (A–E), per-shape `xq` sha256s,
  per-side counters, program/HSACO hashes. `overall: PASS`.
- `quant_dead_hsaco-all.json` — the 152-kernel matrix, per-kernel target,
  HSACO sha256s or error codes.
- `quant_dead_{s1..s4}_{base,dead,new,qd}_counters.json` + matching
  `…-logs/` — raw per-run plugin logs.
- `run_quant_dead.sh` re-runs the whole matrix end-to-end (≈10 min).

## Deployment note

The emulator has no latency model (same caveat as `swa_z128/NOTES.md`), so
no timing claim is made. If/when this ships, the hardware gate is the
campaign's paired per-launch timing convention on the s1 shape
(8×2304, the deployed geometry), with an untouched kernel as control. The
dead-code removal carries no such uncertainty: it is proven unobservable
(byte-identical HSACOs and outputs), so its deployment risk is the standard
recompile risk, not a behaviour risk.
