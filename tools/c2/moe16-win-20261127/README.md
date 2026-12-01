# MoE M=16 row-tile window — [ci-host] side (2026-11-27)

Emulator (rocjitsu gfx1201, [ci-host]) evidence for the M=16 MoE row-tile
variant: bit-exact equivalence against the live serving program and the
wave-instruction census that sets the tile-size finding. The card window
(value on [gpu-host]) is pre-registered below, not yet run.

## Arms

| arm | program | sha256 | bytes |
|---|---|---|---|
| A (base = live serving) | comb_l1 (bundle + moe_pad + FULL 5->2 + c2304 3->2 + T1 combine) | `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6` | 5,872,118 |
| B (moe16 variant) | `tools/c2/ablation/make_moe16.py` + reproduce mode `moe16` | `cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a` | 6,101,177 |

Change (B vs A): the bucketed MoE path is rewired to M16 twins —
16-row tiles, 64-workitem waves, 16x72 x stage, 16x64 y tile, 16x16
inverse stage, `g_moe_bucket_m16` + `g_row_scale_f16_tiles_m16` + the
eight gu/dn `_m16` GEMM twins + four m16 templates; pool geometry
max_tiles = ta/16 + 128. The M64 kernels stay in the program,
unreferenced.

**M16-specific staging fix (the part that makes B sound).** The M64
kernels stage each stage row's one column-quarter of each k-block with
256 workitems (row t/4, quarter t%4), so all four quarters of every
64-row stage row get written. Inherited at 64 workitems, each M16
weight row would get ONE of its four quarters — 3/4 of the staged w/w2
tile uninitialized, read straight by the MMA (no global loads in the
loop). The twins instead stage all four quarters of weight row t: the
k-step pipeline carries whole blocks (nvfp4 36 B = 4 ue4m3 scales + 32
payload bytes; q8_0 34 B = 2 f16 scales + 2 x 32 code bytes), the body
dequant unrolls over the four quarters (same per-(row,k) formula: LUT,
ue4m3 decode, q*s multiply), and four stores per matrix land at columns
0/16/32/48. The x half, per-row MMA sequence and epilogues are
untouched. See the make_moe16.py section comment.

## Shapes (deterministic moe_pad fixtures, balanced: expert a%128, t/16
live rows per expert)

t=64 (ta=512, live=4/expert), t=256 (ta=2048, live=16), t=512 (ta=4096,
live=32). Five-kernel chain per arm: bucket -> gu (k=2304) ->
row_scale -> dn (k=1152) -> combine. Per-arm pool: max_tiles = ta/T +
128, max_rows = T*max_tiles (T = 64/16).

## Equivalence (evidence/compare-t*.out, all PASS)

Per t, per arm: tile_info layout (consecutive tiles per expert,
per-tile live counts, reserve (-1,0)), rowmap/pos bijection; y_final
**bit-exact**; all four intermediates' live rows **bit-exact per id**;
write sets exactly as expected (gu/dn: 16-row wave guard per tile;
row_scale: live rows only); cross-arm dead rows **bit-exact**; s_rows/
act16 dead rows unwritten (0x7E) in both arms.

## Census (wave instructions, emulator; evidence/compare-t*.out [5])

| t | chain base -> variant | factor | gu | dn | row_scale | bucket | combine |
|---|---|---|---|---|---|---|---|
| 64  | 256,578,063 -> 189,321,231 | x0.738 | x0.79 | x0.65 | x0.53 | x0.64 | x1.00 |
| 256 | 261,721,119 -> 194,474,688 | x0.743 | x0.79 | x0.65 | x0.78 | x0.77 | x1.00 |
| 512 | 291,858,154 -> 388,494,404 | **x1.331** | x1.45 | x1.20 | x0.88 | x0.90 | x1.00 |

Global loads (gu/dn staging): t=256 4.23M+3.03M -> 1.42M+0.96M
(x0.33); t=512 4.26M+3.07M -> 2.82M+1.89M (x0.66). Global stores
identical (y writes are per live row).

## The tile-size finding

M16 wins iff the average live rows per expert at the shape is <= 16:
at t=64/256 (live 4/16) the chain wave work drops ~26% (dead-row MMA
eliminated, w staging volume down 2/3); at t=512 (live 32) each expert
gets TWO full M16 tiles, so the per-tile fixed cost (staging the tile's
full-K w rows + x + inverse stage + launch) is paid twice and outweighs
the dead-row saving — the chain is 1.33x the base (gu x1.45, dn x1.20).
Per workgroup the variant stays cheaper (35.5k vs 49.3k wave insts at
t=512); the regression is tile COUNT, not per-tile efficiency. A
production-shape (t ~ 512-class, live 32/expert) deployment therefore
cannot use M16 as-is; the card plan below gates on the shapes where
the emulator says it wins, and the t=512 class is excluded.

## Card window ([gpu-host], this directory) — protocol and tooling

Executes the pre-registered plan above with the two 2026-11-26 addenda:
**trap 29 (timeouts and restore)** — every card invocation is bounded
and the production service is restored+verified on every exit path
including abort, proven by killing the DRY run's hold; and **gate
order** — entry/compile/profile, per-slot A-vs-B dump agreement, then
the A-arm y_final bit-exact against the [ci-host] reference, then perf.
Soak only after WIN.

### Files (all byte-pinned in orchestrate_moe16.sh)

| file | role |
|---|---|
| `orchestrate_moe16.sh` | the window: preflight (production read-only check FIRST, so the trap always knows the production doc) -> backup -> DRY (deploy+dry A, deploy+dry B, bounded hold, operator kill, trap restore) -> A/B measurement -> dump gates -> analyze -> optional do512 + soak. flock-serialized; signal-safe (`sleep & wait`); exit trap restores+verifies on every path |
| `serve-variant.sh` | drop-in deploy/restore, selftest (unchanged from moe_pad, pinned) |
| `run_moe16.py` | [gpu-host] measurement driver (per-kernel module + per-t fixtures + dumps + 5 replays + bounded harness + oracle) |
| `dry_measure.py` | DRY gate: A and B compile+profile+dry-run on the card, bounded per phase |
| `compare_moe16_dumps.py` | gate step 2: card dump-vs-dump + write-set agreement per slot |
| `analyze_moe16.py` | FROZEN decision analyzer (selftest PASS; sha-pinned; do not edit) |
| `clock_state.py` | clock evidence (DPM state, active sclk/mclk, GPU temp) |
| `convert_fixtures.py` / `gen_moe16_checks.py` / `build_moe16_module.py` | [ci-host]-side builders (fixtures -> npy; checks module; per-kernel measurement modules) |
| `patch_measure_span_moe16.py` | the trap-29 patch applied to the shared scratch harness (per-replay `timeout`, `C25_CASE_TIMEOUT` env, default 600 s; a timeout FAILS the case, never hangs) — backup at `measure_span.py.bak-pre-moe16` on [gpu-host] |
| `programs/` | A (comb_l1 base) + B (moe16) loom files, sha-pinned |
| `fixtures/` | 60 npy files (6 t64 + 6 t256 + 48 t512) + MANIFEST.json (window-relative keys, sha256+bytes per file) |
| `refs/` | 6 y_final [ci-host] references (t64/t256/t512 x A/B) |
| `pkgs/`, `docs/` | scratch deploy packages + docs (setup_window.sh; production package never touched) |

### Gate order (frozen)

1. **Entry**: both arms deploy, `/v1/models` live, harness module
   compiles, case profile complete (expectations met, entry found).
2. **Per-slot A-vs-B dump agreement**: live rows bit-exact per id; y_final
   bit-exact; dead rows exactly per the emulator write-set map.
3. **A-arm y_final bit-exact vs the [ci-host] reference** — transfers the
   byte-level equivalence proof to the card. If the A-arm disagrees
   with the [ci-host] reference, the card's base is not the reference
   base: fail closed (no perf verdict).
4. **Perf gate** (frozen analyzer): WIN iff mean relative delta over
   the 4-kernel sum (bucket+gu+rs+dn; cmb control-only) <= -5% AND
   >= 4/6 slots negative AND bucket/cmb per-slot within
   max(2%, 3*sigma_replay); else NEUTRAL / CONTROL_DRIFT / REJECT;
   UNDERPOWERED below 6 slots. `do512` (the emulator-LOSS shape) runs
   after the verdict as a diagnostic cell, out of gate.
5. **Soak** (30-min p50 stability): only after WIN.

### Trap 29 proof (DRY run)

`DRY=1 DRY_HOLD=1800 bash orchestrate_moe16.sh` runs preflight,
backup, deploy+dry A, deploy+dry B, then a bounded 30-min hold with
the production service on arm B. The operator SIGTERMs the
orchestrator during the hold; the exit trap must kill the hold,
restore the production drop-in, restart, and verify (active + drop-in
doc + program sha + /v1/models). That kill+restore sequence is the
proof record; the production measurement then re-runs the full gate
chain on the restored service.

### Card-side observations (measured during the window; not defects)

Two behaviors differ from the emulator and shaped the card comparator
(compare_moe16_dumps.py header):

1. **rowmap reserve -1 fill is partial.** The bucket kernel writes -1 to
   every dead row of every *live* tile, but only some reserve rows
   (A: 39/512, B: 0/512 at t=64). In the emulator the 0x7E sentinel
   masked this (unwritten = "not a live id", like -1); on the card the
   rowmap fill is 0 (a live id), so unwritten reserve rows read as id 0.
   Harmless: reserve rows are never indexed (every consumer goes through
   pos), proven by the bit-exact y_final gate. Checked as: bijection,
   per-id multiplicity, live-tile dead == -1, reserve in {-1, 0}.
2. **Within-tile row assignment is racy, not contractual.** The bucket
   kernel's id->in-tile-row order differs emulator-vs-card (384/512 ids,
   k-swap) and varies run-to-run on the card (pair 2 arm B: the k=2/k=3
   rows swapped for all 128 tiles vs pair 1, every downstream buffer
   bit-exact). Consumers index exclusively through pos, so the per-tile
   ID *set* is the invariant. The downstream modules run with the
   [ci-host]-computed bucket outputs as fixture *inputs* (fixtures/t{t}_
   {arm}_pos/rowmap/…), so the per-id cross-arm data comparison indexes
   the dumps with the *fixture* pos. Indexing with the live bucket
   dump's pos compares the wrong rows whenever the live layout differs
   (that was the pair-2 false alarm: 128 ids "differed" in three
   buffers while y_final was bit-exact). The bucket dump is checked
   structurally: tile_info bit-exact vs fixture, bijection, per-tile id
   sets == fixture.

### Boundaries

Card GPU (card3, 0000:64:00.0) only; `[deploy-root]` read-only (scratch
packages under [user-home]/c2/moe16-win-20261127); the production
package is never touched, only the systemd drop-in; nothing at 84k
(trap 26); scratch under [user-home]/. NO DEPLOY: a WIN reports
what deployment would take (a drop-in to program cf58e1a1… with the
same weights — see RESULTS.md) but does not perform it.


## Limits

- Emulator wave instructions, not device time: the card window is the
  arbiter of value; the census only sets expectations and shape scope.
- Balanced fixtures only (t/16 live per expert, divisible by 16): the
  real routing is unbalanced; M16's win at live<=16/expert degrades as
  experts cross the 16-row boundary (each extra 16 rows of an expert
  costs a full extra tile at the t=512-class penalty).
- All 11 variant kernels compile clean (rdna4 twins on gfx1201, rdna3
  twins on gfx1102, bucket/row_scale/combine target-agnostic); but
  dispatch-level equivalence is nvfp4-only (harness chain) — the q8
  twins are not dispatch-verified yet.
- The pre-staging-fix variant (ffab40f0…) is INVALID: it read
  uninitialized w-stage memory (the 3/4 un-staged quarters). It must
  never be deployed; the pin in reproduce_program.sh is now cf58e1a1….

## Files

- `pins.json` — arm/patcher hashes.
- `evidence/compare-t{64,256,512}.out` — full compare output (PASS).
- `counters/t{64,256,512}.json` — per-kernel extracted counters, both
  arms (wave insts, global loads/stores split, workgroups).
- Harness ([ci-host] scratch, not committed here):
  `[user-home]/moe16/{run_moe16.py,compare.py}`,
  `[user-home]/moepad/fixtures` (deterministic weights).
