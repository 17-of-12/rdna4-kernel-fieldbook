# MoE bucketed padding-row kill (2026-11-26) — equivalence evidence

Task: kill the MoE padding-row stores. [ci-host] only, no card. The bucketed
rdna4 MoE path allocates a 64-row tile per expert plus a reserve pool of
t/8 tiles (512/2048/4096 rows at t = 64/256/512); rows past each tile's
live count (rowmap = -1, pos = -1) are padding. The base program computes and stores those padding rows on every
visit — the epilogue (row-inverse rescale, activation/gus scale, final
store) is unconditional per workgroup, and g_row_scale_f16_tiles rescales
every row it owns. The patch guards the epilogue by the live row.

## Variants

| variant | file | sha256 (first 16) | patcher |
|---|---|---|---|
| deployed (base) | `tmp/reproduce/guarded.loom` | `3037bff8d13c88a2` | — |
| deployed bundle (base for this variant) | `tmp/reproduce/bundle/llm.bundle.loom` | `8d6a44e77e1c` | (5-step bundle, `tools/c2/ablation/bundle/manifest.json`) |
| moe_pad | `tmp/reproduce/moe_pad/llm.moe_pad.loom` | `472c4e015ad0d6ef` | `tools/c2/ablation/make_moe_pad.py` |

Regenerate: `./tools/c2/reproduce_program.sh tmp/reproduce moe_pad` (the
script builds the bundle first if missing, pins every input hash, runs the
patcher's fail-closed selftest, and checks the variant hash; the stored
diff is `moe_pad.diff`). The byte-exact diff is **15 pure insertions,
0 deletions, 0 replacements** (443 bytes) — verified against the bundle
text, not just the hash.

## What the patch does

Three kernels, five guard sites (line numbers are bundle lines, 1-based):

1. `g_row_scale_f16_tiles` (41980; guard at 41998–42057): loads the tile's
   live count (`%rt_view[tile, 1]`, the same word g_moe_bucket wrote and
   the epilogues already use) and computes
   `%rt_row_live = (row % 64) < live`. The whole per-row body (x load,
   absmax reduce, scale write, f16 re-quant store) nests inside the
   existing `scf.if %rt_used` under the new `scf.if %rt_row_live`. Rows
   past the live count keep their pre-filled value (act16 = 0.0, s_rows =
   1.0 — the zero-input values; see fixture note below).
2. `g_moe_ggu_nvfp4_fused_sc_k2304_rdna4` (43746; guard at 44132–44184)
   and `g_moe_ggu_q8_0_fused_k2304_rdna4` (44731; guard at 45027–45072):
   the post-barrier epilogue (inv-frag load, dequant-scale inverse
   rescale, gus load + activation scale, sigmoid, the two fragment
   stores) wraps in the kernel's **existing** per-wave predicate
   `%wave_live = wave_row < wave_rows` (wave granularity: 16 rows per
   wave, 2 column groups). The MMA and the pre-barrier inv writer are
   untouched.
3. `g_moe_gdn_nvfp4_k1152_rdna4` (42483; guard at 42734–42739) and
   `g_moe_gdn_q8_0_k1152_rdna4` (43092; guard at 43298–43303): the
   same epilogue (inv rescale + two fragment stores) under the same
   existing `%wave_live`.

The `kernel.barrier<workgroup>` before the epilogue stays outside the
guard — the inv writer (a workgroup prefix) still runs on every used
tile, so the guarded epilogue reads a fully-written inv view; dead waves
simply never read it.

## Equivalence argument, and the one caveat

`g_moe_combine_sorted_lv` is the sole reader of ys_sorted and it reads
rows only at the pos cursors; g_moe_bucket writes pos only for live rows
(a = pos[a] = assignment index, padding rows get pos = -1 and rowmap =
-1). gu writes act_sorted and row_scale writes act16/s_rows; the only
cross-kernel consumer of those is the dn/combine chain at live rows.
Therefore every value any kernel reads is produced by code the patch
does not change, at rows the patch does not stop computing… except one
wave-granularity corner:

- **Intra-wave dead rows (gu/dn only).** A wave covers 16 rows; with
  live rows 1..15 a tile's wave 0 is live and the variant still
  computes rows 0..15. For **dn** the value of a dead row r in a live
  wave can differ from base: dn reads `act16[r]` directly, and in the
  variant that dead row holds its pre-fill (stale) instead of base's
  zero-rescaled 0.0, so the MMA output for r is stale. For **gu** the
  value is bit-exact even on dead rows: gu's x mapping clamps
  rowmap to token 0 in both arms and its inputs are arm-identical.
  These stale ys rows are never read (combine reads only pos), which the
  bit-exact y_final below confirms.
- **row_scale** is row-granular: it stops writing exactly the padding
  rows and nothing else.
- The patch writes no new values anywhere; it only skips stores.

## Harness ([ci-host] emulator, no card)

Everything lives in `[user-home]/moepad/` on [ci-host] (687 GB scratch;
the earlier attempt died on EDQUOT by writing multi-GB fixtures to
/tmp — do not move these to /tmp).

- `gen_fixtures.py` — deterministic fixtures per shape t ∈ {64, 256,
  512}: h16 = f16 tokens (t×2304), expert weights (fp4 payload + ue4m3
  scales, finite), gus f32 scales; the MoE assignment is **balanced**:
  all 128 experts get exactly t/16 live rows each (4/16/32), the t/8
  reserve tiles stay empty; ta = 8t. act_sorted /
  s_rows / act16 / ys_sorted are pre-filled with the 0x7E sentinel so a
  per-row write map is recoverable from the outputs (a row is written
  iff any of its bytes differs from 0x7E). rowmap's sentinel 0x7E7E7E7E
  is a *positive* i32 — "live" for rowmap is `0 <= v < ta`, not
  `v >= 0`.
- `run_moe_pad.py` — compiles the five chain kernels per arm
  (`loom-compile --format=hsaco` from the bundle / moe_pad modules,
  one root per kernel; the 0.3.0 plugin refuses multi-root modules) and
  dispatches the chain bucket → gu → row_scale → dn → combine per shape
  through the rocjitsu-qual loom-bridge harness on the [ci-host]
  emulators, capturing outputs, instruction-mix logs and wall time.
- `compare.py` — the per-shape guarantee checker (below).

hsaco sha256 (first 16), unpatched kernels byte-identical across arms:

| kernel | base | variant |
|---|---|---|
| g_moe_bucket | `93286d387415b0bd` | `93286d387415b0bd` |
| g_moe_combine_sorted_lv | `bc49431cc2843033` | `bc49431cc2843033` |
| g_moe_ggu_nvfp4_fused_sc_k2304_rdna4 | `4d4d6c6de7311d8c` | `13e8a835e52a40fb` |
| g_moe_gdn_nvfp4_k1152_rdna4 | `6c07425a4177c070` | `360e86b9d2c09a1f` |
| g_row_scale_f16_tiles | `8600914adba04478` | `c7185a2766805a1b` |

## Per-shape guarantees (all PASS at t = 64 / 256 / 512)

1. tile_info, rowmap, pos bit-exact; rowmap live count = ta.
2. y_final (t×2304 f32) bit-exact.
3. Per-row write maps (0x7E sentinel): variant-written set ⊆
   base-written set for every buffer;
   - act_sorted: all shared rows bit-exact (gu dead-row x path clamps to
     token 0, arm-identical inputs);
   - ys_sorted: live rows bit-exact; intra-wave dead rows may be stale
     in the variant (1536 rows at t=64, zero at t=256/512 since live
     rows fill whole waves) — never read;
   - s_rows / act16: the variant writes exactly the live rows; live
     rows bit-exact; base-only rows hold exactly the zero-input values
     (s_rows = 1.0, act16 = 0.0).
4. Dead-store bytes (rows base wrote and the variant left at sentinel)
   match the wave-granularity closed form exactly:

| t | gu (B) | dn (B) | row_scale (B) | total (B) |
|---|---|---|---|---|
| 64 | 28,311,552 | 56,623,104 | 17,756,160 | **102,690,816** |
| 256 | 28,311,552 | 56,623,104 | 14,204,928 | **99,139,584** |
| 512 | 18,874,368 | 37,748,736 | 9,469,952 | **66,093,056** |

Closed form (per visit, 128 used tiles): gu skips
`(4 − ceil(live/16))` dead 16-row wave groups × 2 column groups × 18
out-tiles × 16×16×4 B; dn the same × 36 out-tiles; row_scale skips the
in-tile padding rows × (8 + 2304) B. The reserve tiles were already
skipped by base's `%rt_used` guard — they are not part of the delta.

## Emulator counters ([ci-host], host-sim wall time)

Per kernel, base → variant (Δ). Register pressure unchanged
(sgprs/vgprs identical across arms). "load"/"store" split the
instruction-mix global family (global_load*, s_load* / global_store*,
s_store*; gu/dn store mnemonics are 128 B per wave instruction,
cross-checked against the measured dead-store bytes).

| t | kernel | wgs | wave_inst base→var (Δ) | load base→var (Δ) | store base→var (Δ) | wall s base→var |
|---|---|---|---|---|---|---|
| 64 | bucket | 1 | 5,391 → 5,391 (0) | 88 → 88 (0) | 282 → 282 (0) | 0.00 → 0.00 |
| 64 | gu | 2448 | 161,167,104 → 154,402,560 (−6,764,544, −4.2%) | 4,234,752 → 4,220,928 (−13,824) | 294,912 → 73,728 (−221,184) | 12.44 → 12.10 |
| 64 | row_scale | 8704 | 11,194,368 → 1,884,160 (−9,310,208, −83.2%) | 356,352 → 287,744 (−68,608) | 90,112 → 5,632 (−84,480) | 1.12 → 0.61 |
| 64 | dn | 4896 | 103,011,840 → 99,325,440 (−3,686,400, −3.6%) | 3,004,416 → 3,004,416 (0) | 589,824 → 147,456 (−442,368) | 6.86 → 6.44 |
| 64 | combine | 64 | 960,512 → 960,512 (0) | 112,128 → 112,128 (0) | 4,608 → 4,608 (0) | 0.07 → 0.07 |
| 256 | bucket | 1 | 8,223 → 8,223 (0) | 280 → 280 (0) | 330 → 330 (0) | 0.01 → 0.01 |
| 256 | gu | 2880 | 161,215,488 → 154,450,944 (−6,764,544, −4.2%) | 4,248,576 → 4,234,752 (−13,824) | 294,912 → 73,728 (−221,184) | 12.87 → 12.09 |
| 256 | row_scale | 10240 | 11,354,112 → 3,997,696 (−7,356,416, −64.8%) | 393,216 → 364,544 (−28,672) | 90,112 → 22,528 (−67,584) | 1.22 → 0.81 |
| 256 | dn | 5760 | 103,108,608 → 99,422,208 (−3,686,400, −3.6%) | 3,032,064 → 3,032,064 (0) | 589,824 → 147,456 (−442,368) | 6.86 → 6.61 |
| 256 | combine | 256 | 3,842,048 → 3,842,048 (0) | 448,512 → 448,512 (0) | 18,432 → 18,432 (0) | 0.26 → 0.27 |
| 512 | bucket | 1 | 12,010 → 12,010 (0) | 536 → 536 (0) | 396 → 396 (0) | 0.01 → 0.01 |
| 512 | gu | 3456 | 173,389,824 → 169,353,216 (−4,036,608, −2.3%) | 4,267,008 → 4,257,792 (−9,216) | 294,912 → 147,456 (−147,456) | 14.29 → 13.85 |
| 512 | row_scale | 12288 | 11,567,104 → 6,815,744 (−4,751,360, −41.1%) | 442,368 → 466,944 (+24,576) | 90,112 → 45,056 (−45,056) | 1.35 → 1.08 |
| 512 | dn | 6912 | 110,868,480 → 107,993,088 (−2,875,392, −2.6%) | 3,068,928 → 3,068,928 (0) | 589,824 → 294,912 (−294,912) | 7.68 → 7.35 |
| 512 | combine | 512 | 7,684,096 → 7,684,096 (0) | 897,024 → 897,024 (0) | 36,864 → 36,864 (0) | 0.54 → 0.51 |

Chain wall (emulator host-sim): t=64 20.49 → 19.22 s (−6.2%),
t=256 21.22 → 19.79 s (−6.7%), t=512 23.87 → 22.80 s (−4.5%).

Notes on the counters:

- gu/dn wave_inst deltas are the skipped epilogue only (MMA untouched);
  gu also drops the per-dead-wave gus load (13,824 at t=64/256, 9,216 at
  t=512 — one per dead wave × 2304 used-tile workgroups). dn's epilogue
  has no per-wave global load (its inv scales go through the same LDS
  view the pre-barrier writer fills), hence Δload = 0.
- row_scale at t=512 shows **more** loads in the variant
  (+24,576 = +8 `s_load_b32` per workgroup, all t): codegen re-fetches
  the scalar tile_info/rowmap loads under the new guard. Scalar 4 B,
  negligible against the 387–1,070 wave instructions saved per
  workgroup.
- The t=512 balanced shape has 32 live rows per tile (2 full 16-row
  waves), so gu/dn keep half their waves — the smaller percentages at
  t=512 are the fixture's occupancy, not patch behavior.

## Reproduce

```
cd [user-home]/moepad
python3 gen_fixtures.py          # t=64/256/512 under fixtures/
python3 run_moe_pad.py all       # compile (5 kernels x 2 arms) + run chains + extract counters
for t in 64 256 512; do python3 compare.py $t; done
```

Artifacts under `[user-home]/moepad/`: `hsaco/{base,variant}/`,
`logs/{arm}/t{t}/`, `run/{arm}/t{t}/*.bin`, `counters/{arm}/t{t}.json`.

## Boundaries / not claimed

- No card was used; all numbers are [ci-host] emulator (host-sim).
- The q8_0-fused rdna4 gu/dn kernels carry the identical guard (same
  probes, same epilogue text) but the bridge chain exercised the
  nvfp4 variants; the q8_0 pair is covered by patch-structure only.
- The patch does not touch the reserve rows' handling (base already
  skips them via `%rt_used`), the bucket/combine kernels, or the MMA.
- Residual dead stores remain at wave granularity in gu/dn (rows 1–15 of
  a tile with 1–15 live rows): a row-granular epilogue guard would close
  them but requires per-row branching inside the fragment store — out
  of scope for this patch.

## Card evidence ([gpu-host], 2026-11-26)

Measured on the card (gfx1201, SDK 0.3.0) in the window
`tools/c2/moepad-win-20261127/`: A = deployed bundle `8d6a44e7…`,
B = this variant, 3 interleaved A/B pairs at t=256 + 1 pair at t=512,
5 single-kernel cases (bucket/gu/rs/dn/cmb) at the program's own
max_tiles/max_rows, [ci-host] fixtures, 5 replays, medians.

- **Equivalence on the card: bit-exact everywhere it must be.**
  A-vs-B dumps: bucket's tile_info/rowmap/pos, rs's s_rows/act16 and
  cmb's y_final bit-exact; gu's act_sorted bit-exact on all live rows
  (4,096 at t=256, 8,192 at t=512) with zero diffs on the dead rows
  (base's dead-row stores were the fill value); dn's ys_sorted fully
  bit-exact — the intra-wave staleness caveat is the zero case at both
  t (live rows fill whole 16-row waves). Arm A's card y_final is
  bit-exact against the [ci-host] emulator base reference at both t.
- **Timing (device dispatch p50, medians).** t=256: rs
  41.4 → 17.1 µs (−58.7%, steady across pairs), dn 493–494 → 422–425 µs
  (−14%), gu 898–907 → 874–880 µs (−2.1 to −3.6%), sum of the four
  non-control kernels −7.9 to −8.6% per pair, mean rel Δ −7.41% over
  all four slots; t=512: rs −37.6%, dn −9.8%, gu −0.9%, slot −4.97%.
  Controls: cmb ±0.41% in all slots; bucket ±3.5% at t=256 (an 11 µs
  kernel below the ±2% tolerance's noise floor; mean +0.35%, no
  systematic drift).
- **Frozen pre-registered verdict: CONTROL_DRIFT+UNDERPOWERED** — the
  bucket ±2% per-slot gate failed at its 11 µs scale; reported as
  registered, with the attribution (dn −64.8 µs, rs −22.2 µs, gu
  −20.7 µs, bucket +40 ns) and the mechanism-consistency evidence
  (4/4 slots negative, cmb control tight, dead-store bytes → µs:
  99.1 MB ↔ ~119 µs/visit at t=256).
- Emulator-vs-card order: emulator predicted dn > gu > rs; card shows
  dn > rs ≈ gu. rs's skipped work is pure zero-fill (fully eliminable,
  −58%); gu's guard leaves the MMA + pre-barrier writer running
  (−2.4%).

Reproduce: `tools/c2/moepad-win-20261127/README.md` (evidence/ holds
the copied summaries, raw logs, analyzer output and dump diffs; the
~400 MB of dump .npy files stay on [gpu-host] under
`[user-home]/c2/moepad-win-20261127/runs/*/`).
