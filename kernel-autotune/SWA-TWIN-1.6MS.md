# SWA twin — the 1.6 ms/step, analysed as its own problem

Status 2026-11-28: `g_ink_attn_split_swa_span`/`_swa` and merge
`g_ink_attn_combine_l1`. Card: **40,640 ns/dispatch** (device_tick, 3 replays,
0 ppm; spanfault re-run, grid `{4,8,128}`)
× 40 layers = **1.626 ms/step**.

## What it reads, and its regime

Per dispatch (4 sessions, full 1024-key window): each layer owns a
**distinct** 1040-slot ring, 4096 B/slot (K+V planes `1040×8×32×4×f16`,
`plane_sz = 2,129,920`) → **16.0 MiB** KV read, exactly-once by the
partition proof (no intra-dispatch reuse: each (kh,key) byte read once).
Partial store: `po` `[t]×24×256×32×4×f32` (512 B/slot, every grid
slot written: data below s_eff, sentinels at/above) = **6.0 MiB**;
`pm`/`pl` 0.09 MiB; q/r/rel-bias 0.17 MiB. **Unique total 22.3 MiB.**

L2: the R9700's L2 (8 MB per the project hardware table,
DECODE-ATTN-BOTTLENECK) cannot help: the only re-read traffic is the 64 KB
rel-bias — every KV byte is read exactly once, so no L2 size changes the
traffic: DRAM supplies the whole dispatch. **Regime: DRAM-bound, not L2- or latency-bound**
— 22.3 MiB ÷ 40,640 ns = **574 GB/s = 89.3% of the 643 GB/s floor**; gap to
the full-attention l1 kernel's 89.4%: **0.1 pp**. 4096 WGs leave no occupancy
question.

## Structural waste (quantified)

- *Causal-mask lane idling:* none — the window is by definition all-live
  (every key ≤ the query position); start-of-sequence `nk < 1024` is handled
  by s_eff/chunking, not idle lanes.
- *s_eff vs the read:* s_eff = 128 splits × 8 keys = exactly 1024 — no
  over-read of the window; the waste is per-split *storage*, not reads.
- *40× re-read of the same window bytes:* **refuted** — the 40 launches use
  40 distinct compile-time `swa_off` constants spaced exactly 4,259,840 B
  (one ring) apart: per step the SWA KV is 640 MiB of *unique* traffic, not
  16 MiB × 40 re-reads.
- *The actual waste:* 128 splits force **6.0 MiB of `po` stores/dispatch
  (27% of the byte set)** plus a 128-iteration combine loop when the merge
  needs only the result. The other 16 MiB is the model's 1024-key f16
  window — irreducible without a window/dtype change.

## The variant (built, pinned, bit-exact)

`s_need = (nk+7)/8` → `(nk+31)/32` (128×8 → 32×32 keys/split) in both SWA
split kernels, **sliding-conditionally** in combine
(`scf.select %is_swa_i, (nk+31)/32, (nk+7)/8` — full-attention branch stays
byte-identical). 5 text-exact sites, fail-closed patcher + decoy probes
(`tools/c2/ablation/swa_s32/`), pinned to live `648c2f3c…`; variant
`9a074ca9…`, `reproduce_program.sh <outdir> swa-s32`. Legality (Lark
`SwaSpanPartition.lean`, builds clean, axioms propext/Quot.sound):
`spanNeed32_bound` (`s_eff ≤ 32` under the kernel's own `nk ≤ 1024`),
`spanPartition_1024_32` (exact-once by slot `k/32`, nothing past 32; tight:
`(1024+31)/32 = 32`, `32×32 = 1024`), window structurally 1024 (`%cWIN1`,
no launch argument carries one; model `sliding_window: 1024`).

**Census** (emulator, tick-span-verified grids): split
wave-instr 17,940,480 → 14,954,496 (**−16.6%**, 4096→1024 WGs); combine
948,096 → 268,032 (**−71.7%**); total −19.4%; sim wall −28.5%.

**Equivalence** (end-to-end, no reimplementation — each program's *own*
combine chain executed on its own partials): Q8-quantized gated output
**bit-exact** — 0/12,288 and 0/3,072 flipped bytes (span-deep, t1); merged
f32 state m 0 ulp, l 0 ulp, a ≤ 5 ulp (≤ 5e-7 rel). The byte set drops to 17.7 MiB.

## Card plan (pre-registered)

p50 device_tick of the SWA dispatch **and** combine, operating shape,
spanfault protocol (warmup 1, 10 iters, stop `stable`; 5 samples × 3 A/B/A
pairs, drained/restored, oracle-gated); control = deployed `648c2f3c`,
candidate = `9a074ca9`, interleaved same module build. Accept: p50(cand)
≤ 0.95 × p50(ctl) in ≥2/3 pairs, same sign in all, control bracket ≤ 2%.
**Predicted:** 17.7 MiB ÷ (0.893 × 643 GB/s) ≈ 33.2 µs → **−15…−25%**
(≈ **0.25–0.4 ms/step**); residual ≈ 1.2–1.3 ms/step *is* the regime limit
(89% of a 16-MiB floor). **Tripwire:** any claimed gain > 7.4 µs (40.64 −
33.2) falsifies the hypothesis, not the measurement.

## Friction

- **`mfx` dialect undocumented** (no op-semantics reference in the SDK): a
  numpy merge emulation was a dead end — the gate executes the real combine
  kernels. Run the real kernel, never re-derive a dialect.
- **Bridge argument packing implicit**: launch args packed as 8-byte slots;
  f32/i32 scalars ride the low 32 bits (verified in pack code, not
documented). Cost a verification pass.
- **`&&`/`||` precedence** in the run script built a `combine\nmerge.hsaco`
  filename (rc=3); a `case` fixed it after burning a 12-run matrix.
- **NaN-hostile `array_equal`** on seeded-random fixtures → bit-level
  comparison in the gate.
- **Allocation ≠ traffic**: `po` is allocated for 256 slots
  (`3,145,728` B/tok) but only grid slots are written; the win is in the
  write pattern, not the constant.
- **`lake`/`elan` not on the default PATH** (needed `~/.elan/bin/lake`).

## Bottom line

Not at the limit: a **bit-exact −20% byte lever** lived in the partial-store
path and is now built, proven, pinned. The remaining ~1.2–1.3 ms/step — the
f16 read of the model's 1024-key window at 89% of the DRAM floor — *is* the
regime limit until the window or KV dtype changes.
