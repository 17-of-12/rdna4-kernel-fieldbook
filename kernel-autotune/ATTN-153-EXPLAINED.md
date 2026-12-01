# Why the "153 GB/s" KV load is not the deployed kernel

**Verdict (2026-11-28).** The 153 GB/s / 24%-of-peak figure is the **retired 16-token tile kernel**
(`g_ink_attn_split_span`, pre-L1) measured at 1-span / 184,000 depth. The ledger's §3/§5 attribute it to
"the fp8 l1 dispatch" — that attribution is wrong. The **deployed** `g_ink_attn_split_span_l1` (L1+U4,
program `648c2f3c…`) runs at **575 GB/s = 89.4% of the 643 GB/s unique-byte floor** at the operating
shape. It is not the campaign's 24% outlier; it sits in the same 85–95% band as `g_head_mv` (563 GB/s,
88%) and the projection gemms. None of the three hypothesized causes (line-inefficient / latency-bound /
TLB-bound) holds for the deployed kernel: it is at the DRAM limit. The cause-matched fix for the 24%
kernel was L1 (occupancy + KV-once) and U4 (4-key batched loads + register-cached page base) — both are
already built, deployed, and in `648c2f3c`.

---

## 1. The two measurements, pinned

| # | kernel | shape | time | unique KV bytes | effective BW | source |
|---|---|---|---:|---:|---:|---|
| (A) | `g_ink_attn_split_span` (16-token tile, **retired**) | 1 span, 184,000, l1, fp8 | **2.4593 ms** (A1) / 2.455 (§18) | 376.8 MB | **153 GB/s = 24%** | RESULTS §18:646, §19 (A1/A2 bracket +0.04%) |
| (B) | `g_ink_attn_split_span_l1` + U4 (**deployed**, `648c2f3c`) | 4 spans × 124,434, t=4 (operating) | **1,772,920 ns** (device tick, 3 replays, 0.5% spread) | 1,019.4 MB | **575 GB/s = 89.4%** | spanfault re-run, `results-spanfault-20261127/results-rerun/` |

(A) and (B) are different kernels at different shapes. The ledger's `8 × (2.455 − 0.106) = 18.8 ms` and
`l1 @184K 4.2× off its floor` (2.455/0.586) are (A)'s numbers, carried into §3/§5 under the name "l1".

Cross-checks that (B) is the right operating-shape number:

- **Grid shape matches the launch.** The re-run's `launch_config` is
  `{x:4, y:8, z:256}` × 96 threads — exactly the deployed launch
  `workgroups(%spans, 8, 256)`, spans=4, kh=8, splits=256 (program line 24341).
- **Bytes.** 4 sessions × (K+V) × 1,024 B/position × 124,434 = **1,019,443,328 B** per dispatch.
  Floor @ 643 GB/s = **1,585.5 µs**. Measured 1,772.9 µs → **89.4%**.
- **In-situ agreement.** Pre-U4 L1 in-situ per-layer at the same operating shape was 1.78 ms
  (ledger §4, 2026-11-23) = 573 GB/s = 89%. Instrumented (B) and in-situ agree within 0.4% across
  eras and kernels — the strongest fixture-validity signal available.
- **The 32.1 ms step only closes at ~89%.** If the l1 dispatch ran at 24% of 1,019.4 MB, each layer
  would cost 6.66 ms → 8 layers = 53.3 ms, more than the entire measured 32.1 ms step. The step
  arithmetic requires per-layer l1 ≈ 1.7–1.8 ms, i.e. ~89% of the floor.

## 2. Deployed kernel, from the code (648c2f3c, fresh 0.3.0 compile)

Recompiled `tmp/reproduce/headp40v2/llm.headp40v2.loom` (hash-verified deployed copy) with the pinned
SDK; disassembly + resource report in `~/kvload/l1_live.{asm,report.json,hsaco}`.

**Launch/geometry (program lines 24336–24410).** Grid `(spans, 8, 256)`, WG = 96 threads = 3 subgroups.
`wave = kernel.subgroup.id` → the 3 GQA q-heads of the kh group (`hd = kh×3 + wave`); `lane` (0–31)
covers 32 lanes × 4 B = **128 B = exactly one DRAM line** of one KV head (128 e4m3 dims).
`s_eff = min(256, ceil(n_keys/8))` → 256 at 124,434 keys; chunk = 487 keys/split.

**Per-lane read per key: 4 B K + 4 B V**, stride 1,024 B between keys (one plane position =
8 heads × 128 B). K plane = `arena[layer×2]`, V = `arena[layer×2+1]`, pool-strided by 1,024 B/position
(`%plane_stride = pool × 1024`).

**Coalescing.** Each `global_load_b32` is 32 lanes × 4 B = 128 B = one full HBM line; **line
efficiency is 100% by construction** — every fetched line is entirely useful to the issuing wave.
Per U4 iteration (4 keys) the wave issues 8 loads = 8 fully-used lines = 1,024 B (disasm
`0x17E8–0x180C` K×4 at offsets 0/1024/2048/3072, `0x1840–0x1864` V×4, then the staggered
`s_wait_loadcnt` 7→0 ladder — U4 Phase-A confirmed, §23). The 3 GQA waves of the WG are lockstep
(branches depend only on position, not q/r), so the 2nd/3rd copies of each line hit L1/L2 in-flight
dedup; **DRAM traffic = the unique 1.019 GB**, not 3×.

**Page walk (g_kv_offset8), amortized across 16 keys.** The far-page U4 body (disasm
`0x16F8–0x1C08`, 324 instr/4 keys) keeps the **physical base in 64-bit register pairs**
(`v_add_co_ci_u32_e64` chains; `s_add_co s15, s15, 4` at `0x177C` advances the 4-key counter); the
4 B map entry is read **once per 16-key page**, not per key. Per-key mapping cost ≈ 0.25 B of map
indirection vs 1,024 B of data. The residual per-iteration price is ~45 64-bit address instructions
(e64 adds + cndmask clamps) — ALU, not memory. A page descriptor cache across keys is therefore
**already implemented**: the register pair *is* the cache. (Crossing a page boundary costs one 4 B
map load + base reload; 124,434/16 = 7,778 pages per session, ~31 per wave.)

**Occupancy / MLP (resource report).** VGPR final **66** (peak-live 76), SGPR 35, **0 spills**,
**0 LDS**, 769 static instrs, 23 global loads / 6 stores. `resident_subgroups_per_simd = 16/16`,
occupancy **100%**, limiting resource `max_waves`. (The task's "132–148 VGPR" is the retired
16-tile kernel's §19 number — A variant 148 VGPR peak 163, 56% modelled occupancy.)
Machine residency: 16 subgroups/SIMD ÷ 3/WG → 20 WG/CU → **1,280 WG**; grid 8,192 WG = **6.4
residence waves**. In flight: 4,096 resident waves × 1,024 B burst = **4.19 MB** vs the ~0.32 MB
Little's law needs at 643 GB/s × ~500 ns → **13× MLP headroom; not latency-bound**.

**ALU issue time.** Per wave ≈ 487/4 × 324 ≈ 39.5k slots (+28 co-issued). Six residence waves at
sclk 3,274 MHz (fulladv DPM high) ≈ 0.94 ms < 1.585 ms byte floor (at 2,095 MHz ≈ 1.46 ms, still
below). The dispatch is **memory-bound at the DRAM limit**, with ~0.94 ms of ALU slack.

## 3. Analytical efficiency, checked

- Lines fetched = useful bytes (100% coalescing, dedup at L1/L2 for GQA) → analytical DRAM ceiling =
  643 GB/s. Measured (B): **575 GB/s = 89.4%**; residual 187 µs (10.6%).
- 153/596 = 26% is (A)-vs-head-gemm. (A) was **not** line-inefficient either — its lines were fully
  used too. (A)'s 24% came from: grid 1×8×64 = **512 WG = 40% of the 1,280-WG capacity** (60% of the
  machine idle for the whole dispatch); **148 VGPR → 56% occupancy**; 773 static ALU + 42 loads per
  16-key iteration with per-key waits and **per-key** page-walk indirection; and the 16-token tile's
  **12× KV re-stream** (4.55 GB issued vs 377 MB unique, `DECODE-ATTN-BOTTLENECK.md` §3) served from
  L2 while DRAM moved the unique bytes at 153 GB/s.
- The 10.6% residual of (B) decomposes into normal-band effects: residence-wave tail (8,192/1,280 =
  6.4 → last 0.4 wave at 40% of CUs ≈ 3.8% time-weighted); the 3× GQA L2→CU fan-out (3.06 GB
  logical / 1.773 ms = 1.73 TB/s L2 supply demand); 4 B map entries every 16 keys; pm/pl/po stores
  (98 KB + 98 KB + 12.6 MB ≈ +1.2% bytes); DRAM row behaviour. This is the same band as gemm (88%)
  and head-gemm (93%) — a kernel *at* the DRAM limit, not one 4× off it.

## 4. What this does to the ledger

- `l1 @184K 2.455 ms` (§2 table, §3) is the **16-token tile** kernel (§18 ran on the 2026-11-22
  program `d30ae3eb…`, before L1 existed; §19's baseline A is the same kernel — 14-arg ABI,
  `workgroups(spans,8,64)`). Actual L1 @ 1-span 184K = **1.804 ms = 32%** (§21 "1-span reference");
  L1 @ operating = 1.78 ms = 89% (in-situ); U4 @ operating = 1.7729 ms = 89.4% (fixture).
- `4.2× off its floor` and `66.4% KV load` (ablation D's 1.633/2.459) are (A)'s properties.
- The §4 lever `8 × (1.78 − 0.826) ≈ 7.6 ms` mixes kernels: 0.826 ms is (A)'s no-load skeleton at
  1-span 184K, not l1's operating-shape floor. The true remaining headroom of the l1 dispatch:
  `8 × (1.773 − 1.585) = 1.5 ms/step` **maximum** (reaching 100% of 643 GB/s, unachievable);
  realistic load-path improvement ≤ 0.5 ms/step.
- The "biggest verified reducible term in the decode step" (§5 item 1) was the 16-tile kernel's load
  path — it is **gone**: L1+U4 retired it. The remaining ranked levers for the 32.1 ms step are
  (i) KV byte reduction (e4m3 → smaller, model-level; halves the 1.585 ms floor per layer),
  (ii) residence-wave alignment (s_eff 256 → 240 makes 7,680 WG = exactly 6.0 waves; ≤3.8% of one
  dispatch ≈ 0.07 ms/layer ≈ 0.5 ms/step ceiling; requires pm/pl/po + combine geometry changes,
  i.e. touches the split/combine interface every prior variant kept untouched — not built here),
  (iii) the SWA twin: 40,640 ns × 40 layers = 1.6 ms/step at ~2 MB/session from the f16 ring
  (L2-resident regime; a different card, wrong denominator).

## 5. Fix design (cause-matched)

Cause identified: **the deployed kernel is at the DRAM limit; the 4×-gap premise rests on a
cross-kernel mislabel.** Therefore:

- **No KV-layout change** (per-position interleave, wider per-lane loads, regrouping lanes over
  keys): lines are already 100% used and DRAM already moves the unique bytes at 89.4%; any layout
  rewrite costs store-path/mapping work against a ~0 GB/s expected DRAM gain.
- **No MLP change** (deeper prefetch, more keys in flight, LDS staging): 4.19 MB in flight vs 0.32 MB
  needed; §19's one-stage pipeline already regressed +5.9% on the older kernel and is closed.
- **No page-descriptor-cache work**: the 16-key register pair already caches the page's physical
  base; the map load is 4 B per 1,024 B×16 of data (0.025% of bytes).
- The only structurally-credible residual lever is (4)(ii) tail alignment, bounded at ~0.5 ms/step,
  and it is deliberately **not** built: it breaks the campaign's untouched split/combine interface
  for an unverified share of an unverified 10.6%, and the card below must first confirm the in-situ
  dispatch is actually at the fixture's 89.4% (fixture physicals are sequential per row; production
  pool allocation is believed sequential too, and the 1.78 in-situ ≈ 1.773 fixture agreement
  supports that).

## 6. Card plan (corrected)

- **What to time:** `g_ink_attn_split_span_l1` dispatch at operating shape (spans=4, 8 kh, 256
  splits, depth 124,434, t=4) — the 8 per-step visits. Device p50 from profile-replay
  `device_tick` duration (the 1,772,920 ns protocol), not host wall.
- **Control:** deployed `648c2f3c` program, same module build, same session, interleaved A/B/A.
  5 device samples × 3 pairs (spanfault re-run protocol: warmup 1, iterations 10, stop `stable`;
  service drained/restored around each run).
- **Pre-registered rule:** accept a candidate only if p50(cand) ≤ 0.95 × p50(ctl) in ≥2 of 3 pairs,
  same sign in all pairs, control-bracket spread ≤ 2%, oracle-gated. **Arithmetic tripwire: any
  claimed gain > 0.188 ms/dispatch (floor 1,585.5 µs) is impossible at the operating shape and
  falsifies the hypothesis, not the measurement.** A "24% → 89% fix" would require the control to
  read ~6.66 ms; it will read ~1.77 ms.
- **Predicted gain:** load-path redesign: **0** (already at 89.4%, inside the gemm band). Tail
  alignment (if ever built): ≤ 0.07 ms/dispatch → ≤ 0.5 ms/step (1.6% of 32.1 ms). Step-level
  levers above 1 ms: KV byte reduction (floor is 1.585 ms/layer; fp8→fp4-class halving saves
  ~0.8 ms/layer → ~6 ms/step, model-level) and the SWA-twin card (1.6 ms/step, separate analysis).

## 7. Evidence

- Fixed fixture + re-run: `tools/c2/results-spanfault-20261127/NOTES.md`,
  `results-rerun/results.json` (l1 p50 1,772,920 ns, 3 replays, 5,097 ppm),
  `results-rerun/raw/g_ink_attn_split_span_l1/r1.jsonl` (launch config, device_tick duration),
  `fixtures/fa_meta.npy` (4 × active sessions @ 124,434), `fulladv.module.loom` case `@cfa_…`
  (spans=4, t=4, blocks=12,288, layer=0; arena 9,286,844,416 B).
- Deployed program: `tmp/reproduce/headp40v2/llm.headp40v2.loom` (`648c2f3c…`, headp40v2); l1 kernel
  lines 24336–24410; launch at 52431 (and 54003/55570, per-layer kv_slot).
- Fresh compile of the deployed program: `~/kvload/l1_live.asm` (far-U4 body 0x16F8–0x1C08; 8 loads
  0x17E8–0x1864; wait ladder 0x1870–0x18C0), `l1_live.report.json` (VGPR 66/76, 0 spills, 0 LDS,
  16/16 subgroups/SIMD, 100% max_waves).
- The (A) kernel's record: RESULTS.md §18:637-677 (2.455/16.573 @ 184K), §19 (A1 2.4593, D 0.826,
  148 VGPR / 56% / 773 ALU / 42 loads), §21 (L1 1-span 184K = 1.804), §22–23 (U4 −25% at 184K,
  Phase-A disasm), `DECODE-ATTN-BOTTLENECK.md` §3 (12× re-stream, 310 instrs/key).
- Ledger claims under correction: `[project-home]/projects/lean-kernel/docs/30-REMAINING-LEDGER.md`
  §2:56, §3 (2.4593/153/24%/66.4%/4.2×), §4 (7.6 ms lever), §5 item 1.
