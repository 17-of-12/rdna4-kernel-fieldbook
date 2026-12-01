# T1 level-1 tiled combine (`combinel1`)

Variant of the deployed `g_ink_attn_combine` (fullc2304, `9bcdfe18…`,
RESULTS.md §41): the serial online-merge loop is split 4 ways over the
split axis by a second kernel, the **level-1 falsifier of the T1 plan**
(25-KERNEL-TECHNIQUES.md technique T1; 15-KERNEL-QUEUE "Queue holes"
row 3). This note is the re-derivation (deliverable 1), the build
record, the emulator census (deliverable 3), the correctness records
(deliverable 4), and the card window plan (deliverable 5).

Status as of this writing: **built, compiled, censused, correctness-
gated on the emulator. Not on the card. Not deployed.**

---

## 1. Re-derivation of the arithmetic (independent of the lost scratch)

The scratch plan (`[user-home]/l1fals`) no longer exists on this
machine; every number below is re-derived from the campaign record
(RESULTS.md §30) and the kernel source, not copied from the plan.

### 1.1 Working set

Shape: t=16 capacity, **L=4 live rows** (the four-session production
shape), 24 heads, s_eff splits, one wave per (row, head).

Per split s and (row, head): `po` holds 32 lanes × 4 f32 × 4 B = 512 B;
`pm`/`pl` hold 1 f32 = 4 B each.

| s_eff | po | pm+pl | total |
|---|---|---|---|
| 256 (full C) | 4×24×256×512 B = **12,582,912 B = 12.58 MB** | 2×4×24×256×4 B = 0.19 MB | 12.78 MB |
| 128 (SWA 1024) | 6.29 MB | 0.095 MB | 6.38 MB |

The plan's load-bearing 12.58 MB is the `po` plane alone; it is exact.

### 1.2 Roofline and where the kernel actually runs

R9700 DRAM peak: 640 GB/s.

| shape | roofline (po) | roofline (total) | measured (§30, deployed online merge) | efficiency (total WS) |
|---|---|---|---|---|
| s_eff=256 | 12,582,912/640 GB/s = **19.66 µs** | 19.97 µs | 64.07 µs (64.24/63.68/64.28 median of 5 × 3 pairs) | **31.2%** |
| s_eff=128 | 9.83 µs | 9.99 µs | 34.13 µs (34.12/34.04/34.24) | 29.3% |

The plan's "64.2 µs at 31.2% of the 640 GB/s peak" is the total-working-
set figure (12.78 MB / 64.07 µs = 199 GB/s = 31.2%). **The premise
holds.** At ~30% of the bandwidth roofline in both shapes, the kernel is
not DRAM-bound; §30 already says so ("latency-bound, not DRAM-bound").

### 1.3 Why it is latency-bound

One 32-lane workgroup per (live row, head) → **96 waves at L=4**. The
gfx1201 R9700 has ~30 CUs × 4 SIMDs = ~120 SIMDs, i.e. **fewer than one
wave per SIMD**: there is no co-resident wave to hide any latency. Each
wave must then run s_eff iterations of a *dependent* chain
(load pm/pl/po → `maxnumf` → `subf` → `expf` → rescale the 128-f32
accumulator → add) where iteration i+1 needs iteration i's new `m`.
Memory latency and the exp/rescale chain are both exposed, serially.

### 1.4 The two-point fit (the model used for predictions)

Fitting time(s) = F + k·s to the two measured points:

    k = (64.07 − 34.13) / (256 − 128) = 0.2339 µs/iteration
    F = 34.13 − 128 × 0.2339 = 4.22 µs   (prologue + Q8 epilogue)

Check: F + 256k = 64.1 µs ✓ (residual < 0.1 µs — the per-iteration cost
is shape-independent, as a serial chain should be).

### 1.5 Expected saving of the level-1 split

The split makes **4 waves per (row, head)** (grid z=4), so 384 waves at
L=4 ≈ 3.2 per SIMD: latency is now hideable by wave interleaving, and
each wave's serial chain is s_eff/4 long. Group size is
`gs = ceil(s_eff/4)` — 64 at C=256, 32 at SWA-128 — so **all four
groups are active and balanced at both production shapes** (a fixed
64-wide group would idle half the grid at s_eff=128 and forfeit the SWA
saving; the plan's 16 µs SWA number only holds with balanced groups).

L1 chain cost ≈ F + F_p + (s_eff/4 + 4)·k + σ, where F_p is the second
(prologue-only) entry and σ the partial store/load round trip
(~1–3 µs combined, 520 B per group):

| shape | base (measured) | L1 chain (model) | saving (model) | plan's saving |
|---|---|---|---|---|
| s_eff=256 | 64.07 µs | ≈ 4.2 + 1.5 + 68×0.234 + 1.5 ≈ **23 µs** | ≈ 41 µs | 37 µs |
| s_eff=128 | 34.13 µs | ≈ 4.2 + 1.5 + 36×0.234 + 1.5 ≈ **15.6 µs** | ≈ 18.5 µs | 16 µs |

(The emulator census in §4 verifies the instruction accounting exactly,
per workgroup: base = 320 + 67·s_eff; L1 = 101 + 74·(s_eff/4); merge =
451 constant (always folds 4 partials). The per-(row, head) critical
path therefore drops 17,472 → 5,288 wave instructions (3.3×) at
s_eff=256 and 8,896 → 2,920 (3.05×) at s_eff=128; the 74 vs 67
per-iteration cost is the L1 loop's extra scalar bound handling.)

Per four-session decode step (8 launches at s_eff=256, 40 at s_eff=128 —
the §30 launch accounting): **plan: 8×37 + 40×16 = 936 µs ≈ 0.94 ms;
model: 8×41 + 40×18.5 ≈ 1.07 ms**. Same order; the plan sits at the
conservative end. As a fraction of the 30.5 ms step: ~3–3.5%.

**Verdict: the arithmetic holds.** The working set, the roofline, the
latency-bound diagnosis, and the expected saving (≈0.9–1.1 ms/step,
0.936 ms by the plan's own model) all re-derive cleanly from primary
sources. Proceed to build.

What the model does **not** promise: the s_eff=128 prediction (≈15.6 µs)
sits between the plan's bless line (≤15 µs) and its kill line (>20 µs).
The SWA shape is the coin-flip of this variant; the card window exists
exactly to resolve it.

---

## 2. Design (as built)

Two kernels, inserted between the deployed combine and
`g_ink_attn_split_span`; nothing else in the kernel area changes, and
each of the 96 combine launch sites (48 in `llm_advance`, 48 in
`llm_verify`) is rewired to the two-launch chain:

```
kernel.launch @g_ink_attn_combine_l1[%t](%t, %swa_N, %info, %pm, %pl, %po, %cmb_a, %cmb_ml)
kernel.launch @g_ink_attn_combine_l1_merge[%t](%t, %info, %cmb_a, %cmb_ml, %sink_buf, %gate, %att16q)
```

- **`g_ink_attn_combine_l1`** — grid (tokens, 24, 4), 32 lanes. Wave
  (tok, hd, gz) folds splits `[gz·gs, min(gz·gs+gs, s_eff))` with the
  base's identical online step, starting from (m, l, a) = (−FLT_MAX, 0,
  0), and stores the partial (a: 128 f32, m, l) to scratch. Same s_eff
  formula as the base (incl. the SWA `w_low` path). Dead rows and
  out-of-range groups store the empty partial (−FLT_MAX, 0, 0), so the
  merge sees well-formed data in every case.
- **`g_ink_attn_combine_l1_merge`** — grid (tokens, 24, 1), 32 lanes.
  Keeps the base's `%live` guard and `scf.if` structure (dead rows
  short-circuit to `%res = 0` exactly as the base — a −inf sink on a
  dead row can never propagate), starts at (sink, 1, 0), folds the four
  group partials in order gz=0..3 with the identical step, then runs
  the base's **byte-identical** epilogue + Q8 quantization.
- **Scratch** (per launch, allocated next to the existing %pm/%pl/%po
  in both commands, sized by `%t_dec`): `%cmb_a` = tokens×24×4×512 B,
  `%cmb_ml` = tokens×24×4×8 B — **49,920 B/token**, matching the plan's
  layout. At t=16: 786,432 B + 12,288 B per launch, freed per launch.
- The C=16 listed twin `g16_ink_attn_combine_listed` and the dflash
  command (its own %pm/%pl/%po, never launches the combine) are
  untouched — enforced by the patcher's fail-closed probes and the
  post-patch byte-invariance check.

**Numerics.** A reassociation, not bit-identical: the base folds
((sink, s0, s1, …); the variant folds (sink, (s0..s_g−1), (s_g..), …).
Same function, different rounding order. Tolerance class: the campaign's
combine-reassociation gate (c25_cmb): per-code-byte max_distance ≤ 1,
meta atol/rtol 2.0/2e-3. The pre-quantization error is measured
separately (§5.3).

## 3. Build record

| item | value |
|---|---|
| base (pinned input) | `9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb`, 5,844,674 B — deployed, regenerated with `tools/c2/reproduce_program.sh <outdir> fullc2304` |
| patched program | `llm.comb_l1.loom`, sha256 `13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6`, +336 lines, 96/96 launch sites rewired, net scratch 49,920 B/token·launch (49,152 a + 768 ml) |
| patcher | `make_comb_l1.py` (text-exact, fail-closed, `--selftest` green) |
| SDK / target | hrx-loom 0.3.0 (`[user-home]/loom-0.3.0/.venv/bin/loom-compile`), `amdgpu:gfx1201` |

Compile gate (standalone `--root` compiles, gfx1201):

| kernel | HSACO | vgpr/sgpr/spills | instructions | occupancy |
|---|---|---|---|---|
| `g_ink_attn_combine` (base) | 9,184 B | 23/22/0 | 388 | 100% (max_waves) |
| `g_ink_attn_combine_l1` | 9,192 B | **17/24/0** | 199 | 100% (max_waves) |
| `g_ink_attn_combine_l1_merge` | 9,208 B | 24/20/0 | 347 | 100% (max_waves) |

A kernel that does not compile is not a design: **both new kernels
compile standalone for gfx1201** with zero spills and VGPR at or below
the base (the 17-VGPR L1 body is the 64-iteration loop; the 24-VGPR
merge carries the quantization epilogue).

## 4. Emulator census (Rocjitsu bridge, 4-workgroup split exercised)

Canonical fixture (seed 900256, ctx 8192, pos=8176+tok, all 16 rows
live, C=256) so s_eff=256 at sliding=0 and s_eff=128 at sliding=1 —
the same two shapes as the c25_cmb campaign. Grids actually dispatched
(harness `harness: ok` lines, `workgroups` from the counters):
base `[16,24,1]` = 384 workgroups; L1 `[16,24,4]` = **1,536
workgroups — the 4-workgroup split, exercised**; merge `[16,24,1]` =
384. All 16 rows are live here (worst-case occupancy); production L=4
scales the wave count by 4/16 (96 base waves < 128 SIMDs — the
latency-bound regime; 384 L1 waves = 3.0/SIMD).

Per-dispatch (Rocjitsu emulator, gfx1201 R9700 preset; host-sim,
census only — not GPU time):

| shape | kernel | dispatches | wave instrs | global instrs | wave instrs/WG | global/WG |
|---|---|---|---|---|---|---|
| s_eff=256 | base `g_ink_attn_combine` | 1 | 6,709,248 | 298,752 | 17,472 | 778 |
| s_eff=256 | L1 `…_l1` | 1 | 7,429,632 | 305,664 | 4,837 | 199 |
| s_eff=256 | merge `…_l1_merge` | 1 | 173,184 | 7,680 | 451 | 20 |
| s_eff=256 | **chain total** | **2** | **7,602,816** | **313,344** | | |
| s_eff=128 | base | 1 | 3,416,064 | 151,296 | 8,896 | 394 |
| s_eff=128 | L1 | 1 | 3,792,384 | 158,208 | 2,469 | 103 |
| s_eff=128 | merge | 1 | 173,184 | 7,680 | 451 | 20 |
| s_eff=128 | **chain total** | **2** | **3,965,568** | **165,888** | | |

Reading: the chain adds one dispatch and +13.2% (256) / +16.1% (128)
wave instructions and +4.9% / +9.6% global instructions — the price of
4× more workgroups paying prologues and moving the 49,920 B/token
partials. This is the expected trade: the base is latency-bound, not
instruction-bound (§1.2–1.3), and the per-wave serial chain drops
256→64 / 128→32 iterations (17,472→4,837+451 / 8,896→2,469+451 wave
instrs per (row, head) of the critical path). The merge's 173,184 is
shape-independent (always folds 4 partials) ✓. Records:
`[user-home]/t1/combl1/bridge/chain.json` + per-run
`logs_{base,l1,merge}_s{0,1}/counters.json`.

## 5. Correctness on the bridge

### 5.1 Shipped bytes (c25_cmb gate)

Both shapes **pass** (records `bridge/eq_s{0,1}.json`):

| shape | codes (49,152 B) | max distance | meta (atol 2.0 / rtol 2e-3) | dequant max abs diff |
|---|---|---|---|---|
| s_eff=256 | 0 / 49,152 differ | **0 — bit-exact** | bit-exact (max diff 0.0) | 0.0 |
| s_eff=128 | 2 / 49,152 differ (4.1e-5) | **1** (tok 14, hd 19, lane 8: −7 vs −6) | allclose; d16 max 4.77e-7 (one Q8 step), qsf max 1.0 | 1.49e-3 |

This is exactly the campaign's shipped-B tolerance profile (B was
bit-exact at 256 and 1 code byte / 1 meta step at 128; we are 2 code
bytes / 1 meta step at 128 — same class, the reassociation error
before Q8, §5.3, is sub-quantum).

### 5.2 Per-shape notes

s_eff=256 bit-exact: with gs=64 the four group partials at this shape
round such that the two-level fold lands on identical Q8 codes for the
whole canonical fixture. s_eff=128: gs=32, all four groups active;
2 bytes at one code step, one meta step — the gate's tolerance class
(max_distance ≤ 1, meta allclose) holds with margin.

### 5.3 f32 intermediate (pre-quantization)

Diagnostic build `comb_l1_diag.loom` (sha `ee1d6dcf…`, derived from the
patched program by text-exact surgery; the base combine and the merge
kernel with the Q8 epilogue replaced by a plain f32 store of the
`att*sigmoid(gate)` vector; loop bodies byte-identical to shipped). All
six diagnostic dispatches ran rc=0 on the bridge; per-element diff of
the two 16×24×128 f32 activations (records `diag/f32_diff_s{0,1}.json`):

| shape | max abs diff | mean abs diff | max rel diff | n nonzero / 49,152 | allclose(5e-3, 5e-3) |
|---|---|---|---|---|---|
| s_eff=256 | **2.68e-7** | 8.7e-9 | 7.7e-3 (at a \|x\|≈3.5e-5 element) | 44,948 (91%) | yes |
| s_eff=128 | **1.64e-7** | 9.0e-9 | 5.2e-3 (at a near-zero element) | 43,316 (88%) | yes |

Worst element @256: base 0.25523948669 vs l1 0.25523975492 (abs diff
1.56e-7, ~0.6 ppm of the element). The ULP-distance statistic in the
JSONs is dominated by near-zero activations (ULPs are ~1e-12 there) and
is not a meaningful reassociation metric; the absolute/relative rows
are. 91% of elements differ by <3e-7 absolute: reordering the 256-term
addition changes nearly every rounding, as expected — the point is the
magnitude (≤2.7e-7 abs vs a quantum of amax/127 ≈ 2e-3), i.e.
~4 orders of magnitude below the Q8 step, which is why the shipped
bytes stay within the c25_cmb class.

## 6. Card window plan (deliverable 5)

Protocol (campaign convention, §30): quiet card, service drained; the
patched program B carries the base kernels, so the base combine
measured inside B is the same-run control; per-launch device time,
median of 5 profiled replays, ≥3 interleaved A/B pairs; oracle
expectations (`max_distance ≤ 1` / meta `atol/rtol`) before any timing.
The combine launch is one of 96 per step, so measure it per launch (the
`c25_cmb` case shape), not per step.

Pre-registered decision rule (the scratch plan's card window):

| chain time (per launch, median) | s_eff=256 | s_eff=128 |
|---|---|---|
| bless (ship) | ≤ 24 µs | ≤ 15 µs |
| kill | > 30 µs | > 20 µs |
| iterate (between) | 24–30 µs | 15–20 µs |

Model expectations: ≈23 µs @256 (bless-side), ≈15.6 µs @128 (between
bless and kill). If the s_eff=128 chain lands in the iterate band, the
levers in order: (a) the merge kernel reads 4×520 B per (row, head) —
coalesce the `cmb_ml` loads (lane 0 only → a 1-wave gather today) by
having all 4 lanes read their group's (m,l); (b) drop the L1 partials
to f16 (a: 128×2 B) — the partials are rescaled exponentials, f16's
exponent range covers it and the merge re-scales before use; (c) a
level-2 tree (16 groups × 16 splits + 2 merges) — only if (a)+(b) miss
the bless line. Kill above 30/20: retire T1 to level-0 (the deployed
online merge already took the read-once win; §30) and re-open only with
a hardware change.

Card time budget: ≤ 45 m (compile gate + oracle + 6 timing rounds +
restore), service stopped for the window and restored with the sha
re-verified (campaign convention, §30 provenance).

## 7. Provenance

- Patched program + HSACOs: `[user-home]/t1/combl1/` (scratch, trap 22);
  bridge workdirs `[user-home]/t1/combl1/bridge/s{0,1}/{base,l1,merge}/`,
  logs `…/logs_{base,l1,merge}_s{0,1}/`, chain census `…/chain.json`,
  eq records `…/eq_s{0,1}.json`; diagnostic `…/diag/`.
- Patcher + harness + checkers committed in this repo:
  `tools/c2/ablation/combinel1/` (commits in git log `combinel1:`).
- Campaign numbers: RESULTS.md §26.4 (launch accounting), §30 (measured
  base times, working set, latency-bound verdict, tolerance class).
- Card window executed 2026-11-26 (results in §8); still no deployment;
  the deployed program was untouched.

## 8. Card window results (2026-11-26, gfx1201 card GPU-df296ae…)

**The first attempt (15:13, driver 64c2787) hung and had to be killed at
21:36.** It hung 6 h 22 min on the first L1 case (`cmb4l1live` r1) of the
B0 oracle, on the card only — the emulator was clean. Root cause was a
harness fault, not the kernel: the generated case declared the `cmb_a`
scratch as `(t*24+hd)*4*512` = 196,608 B, but the L1 kernel indexes it as
`((t*24+hd)*4+g)*512` for all four groups `g<4`, i.e. 4× that = 786,432 B
for s=16. The quarter-sized declaration made both L1 dispatches (the L1
store and the merge read) touch 589,824 B past the declared buffer; on
silicon the first L1 case never produced a sample (no dmesg page fault,
no RAS event — the access landed in the mapped input ring and the
dispatch sequence stalled). The emulator had the correct scratch size
and therefore passed. Fix (commit d997190): `CMB_A_SIZE` now carries the
×4 group span, every benchmark invocation is bounded by a per-case
timeout (`C25_CASE_TIMEOUT`, default 600 s), and the driver traps on any
exit to restore+verify production. With the fix the identical B0
completed in 23 s.

Run of record: 2026-11-26 22:02–22:08, program `13762314…feaa3e6`
(`llm.comb_l1.loom`), service stopped for the window and restored +
verified afterwards. Oracle gate (`c25_cmb` class, §5):

| gate | result |
|---|---|
| codes, s_eff=256 chain vs base dump | 0 diff bytes (bit-exact) |
| codes, s_eff=128 chain vs base dump | 1 byte at distance 1 (pre-registered ≤ 1) |
| meta, both shapes | max_abs_diff 1.0, allclose |
| base-in-B vs base-A (s256 + s128) | byte-identical |

Timing (5 profiled replays × 3 interleaved rounds, per-launch median):

| shape | base A | base-in-B | variant chain (per-run) | Δ (µs) | verdict (rule) |
|---|---|---|---|---|---|
| s_eff=256 | 54.04 (53.28/53.24/54.20) | 53.28 (53.80/53.28/53.04) | **20.72** (20.96/19.60/20.80) | 33.32 | **BLESS** (≤24) |
| s_eff=128 | 29.80 (29.84/29.80/29.64) | 29.80 (29.72/29.84/29.80) | **13.48** (13.52/13.48/13.44) | 16.32 | **BLESS** (≤15) |

(pooled medians of 15 profiled samples; per-run medians of 5 in parentheses.)

Controls: `swa184000` A/B ratios 0.986/1.001/0.995 — clean. One control
flag fired: same-run base-in-B run3 at s_eff=256, B/A = 0.9786 (2.1% > 2%).
Per the pre-registered protocol the absolute verdict stands on the
same-run base only, stated here: against the same-run base-in-B the chain
saves 32.56 µs (256) / 16.32 µs (128) — still BLESS on both lines.
The §30 window base (64.07 µs at 256) is superseded by the same-run base
(54.04) for this window — service incarnation and thermal state differ;
the same-run control is the yardstick the plan pre-registered.

Step scaling (PLAN LINE — isolated quiet-card chain spans, production
interleaving may differ; both shapes bless, both contribute):
8 × 33.32 + 40 × 16.32 = **919.36 µs/step**.

Boundary verification (all after the trap restore): unit active;
`/v1/models` = `inkling-fp8-4x192k`; drop-in sha `1648d4f9…` unchanged
(matches the window backup that resolves to program A); completion
verified; VRAM 18.2 GB = model-resident baseline; no new GPU page
faults (last dmesg fault 2026-11-25 19:32:58, pre-window).

Provenance: `[user-home]/c2/combwin-20261127/results/` (`A0_oracle`,
`B0_oracle` incl. `eq_*.json`, `A1..A3`, `B1..B3`, `analysis.json`),
driver `tools/c2/combwin-20261127/driver.sh` (d997190), logs
`pair_master.log`, `driver_realrun.nohup`.

## 9. Deployed (2026-11-27)

The level-1 combine is now LIVE: composite `13762314b8c0693d…`
(5,872,118 B = deployed `9bcdfe186111f89a…` + this patch, 1:1 launch
replacement, scratch 49,152 B/token declaration-verified by
`check_scratch_span.py`). Card oracle: s_eff=256 byte-exact, s_eff=128
one byte at distance 1 (same token/head/lane as the emulator), base-in-B
byte-identical. Pre- + post-deploy soaks at the trap-26 band
(128.20/125.04 and 131.34/129.48 tok/s; floor 99.96; same-night live
control 124.46 → +0.5…+5.5%, consistent with the 919.36 µs/step
plan line ≈ 2.9% of step). Full record:
`kernel-autotune/RESULTS.md` §42; window + verdicts
`tools/c2/combl1-deploy-20261127/`.
