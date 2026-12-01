# g_ink_attn_combine single-pass online merge — the read-once variant

Status 2026-11-25: **built and pinned; emulator-measured (counts +
numerics, SDK 0.3.0); measured on the card: NEUTRAL — mean of the six
paired ratios 1.1993 (per sliding value 1.2075 / 1.1910), below the
1.30 WIN gate; not deployed.** Full record in `kernel-autotune/RESULTS.md`
§30; results block at the bottom of this file.

## The change

`g_ink_attn_combine` (def line 23566 of the deployed program
`3037bff8…`) reduces the C-split partials for one (token, head) per
workgroup (grid `tokens × 24 × 1`, 32 lanes = 1 wave). The base does
**two traversals** over the `s_eff` partials:

```
23637-23642  pass 1:  mx = max(sink, max_s pm[s])                 [pm read #1]
23643-23644  s_sh = sink - mx;  d0 = exp(s_sh)
23645-23656  pass 2:  d = d0 + Σ pl[s]·exp(pm[s]-mx)   (fmaf chain)
               a = Σ po[s]·exp(pm[s]-mx)             (vfmaf chain)   [pm read #2, pl, po]
23657-23660  att = a·(1/d);  res = att · sigmoid(gate)
```

The variant (this variant) fuses the two traversals into **one online
merge**, keeping the running max `m`, normalizer `l` and accumulator `a`
in registers:

```
m = sink, l = 1.0, a = 0
for s in [0, s_eff):
    nm = max(m, pm[s])
    l  = l·exp(m-nm) + pl[s]·exp(pm[s]-nm)
    a  = a·exp(m-nm) + po[s]·exp(pm[s]-nm)
    m  = nm
att = a/l
```

The partials pm/pl/po are read **once**. The launch signature, the
launch config, the `s_eff` formula (lines 23623-23630, untouched), the
sink load, and the gate/quantization epilogue are byte-identical; the
C=16 twin `g16_ink_attn_combine_listed` (line 31548, same two-loop
shape, different views) is untouched. 20 lines changed in one kernel,
net 0 lines.

**Numerics: this is a reassociation, not a bit-identical transform.**
The online merge rescales (l, a) by exp(m_old − m_new) at every split
whose max rises, and its l/a updates are mul+add where the base's are
fmaf. Same mathematical function, different rounding order. The
campaign tolerance class for combine reassociations is atol/rtol 0.005
(audit 2026-11-24, Q3 — "merge2/rescale reassociates, gate is
atol/rtol 0.005 (not bitwise), and A4's pairwise merge2 already passed
that gate"). Measured below.

## Identity

| | |
|---|---|
| base | `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2` (6,054,850 B, the deployed program) |
| variant | `d4b98b1384ea53d1795b9666962e897ef335a6f319e60f29f72aa162e5b2c6ec` (6,054,857 B) |
| patcher | `tools/c2/ablation/make_cmb_merge.py` (text-exact, fail-closed, `--selftest`; deployed-sha pin, exactly-one OLD-block probe scoped to the combine section, golden counts, listed-twin invariance) |
| reproduce | `./tools/c2/reproduce_program.sh <outdir> cmb-merge` (step [5/5], hash-pinned `WANT_CMBMERGE=d4b98b1384ea`) |

## Legality

- Same reads, same live set: both versions read pm/pl/po for exactly
  `s in [0, s_eff)` with the identical per-token `s_eff`; slots ≥ s_eff
  are never read by either (RESULTS.md §27.2 structural correctness).
- Same math up to associativity (f64 values identical; rounding order
  differs — measured, below).
- ABI unchanged: identical entry symbol, launch args, grid
  (`tokens × 24 × 1`) and workgroup size (32). Both HSACOs compile
  under SDK **0.3.0** (production compiler) to gfx1201: vgprs 24 /
  sgprs 128 / 0 spills / 100% occupancy, identical for base and variant.

## Numerics — measured on the emulator, base vs variant, identical inputs

Fixture: the canonical combine shape of `make_cmb.py` (documented seed
900256, ctx 8192, pos 8176+tok, all 16 rows live): pm ~ N(0,1),
pl ~ exp(N(0,1)), po ~ N(0,1), sinks ~ U(-1,1), gate ~ N(0,1). Two
launches on the same bytes: sliding=0 → s_eff=256 (full-C loop) and
sliding=1 → s_eff=128 (production SWA shape). Bridge
(`gen_cmb_bridge.py` + `run_bridge.sh`), both programs, same inputs.

**Pre-quantization f32 attention output** (measured with a diagnostic
build that raw-stores `%res` instead of the Q8 epilogue — not shipped):

| shape | elements | differing | max abs | worst ulps | max rel¹ | atol/rtol 0.005 |
|---|---:|---:|---:|---:|---:|---|
| s_eff=256 | 49,152 | 41,999 (85.4%) | 1.19e-07 | 8 (at 0.137) | 1.35e-02 | **PASS** |
| s_eff=128 | 49,152 | 39,901 (81.2%) | 1.64e-07 | 11 (at 0.224) | 4.15e-03 | **PASS** |

¹ The max-relative cases sit at \|res\| ≈ 5.7e-7 (near-cancellation
elements); the absolute deviation there is ≤1.2e-7, i.e. ~4·10⁴× under
the 0.005 atol. The allclose-form gate `|a−b| ≤ atol + rtol·|b|` passes
at every element, both shapes.

**Shipped output** (Q8 codes + meta, the bytes the next GEMM consumes):

| shape | code bytes | max distance | meta d (f16) | qsum |
|---|---:|---:|---:|---:|
| s_eff=256 | 0 / 49,152 differ | 0 | 0 | 0 |
| s_eff=128 | 2 / 49,152 differ | 1 | 0 | maxabs 1.0 (one code step) |

Both shapes are inside the campaign's c25_cmb gate (per-code-byte
max_distance 1, meta atol/rtol — `make_cmb.py`). The s_eff=128 dequant
max-relative of 1/6 is one 8-bit code of magnitude 6 stepping by one —
quantization granularity, not attention error.

Verdict: **not bit-exact at f32; within the atol/rtol 0.005 class by
4-5 orders of magnitude on the absolute scale; bit-exact (s_eff=256) or
1 code step (s_eff=128) on the shipped 8-bit output.**

## Emulator counts — SDK 0.3.0, gfx1201 preset, t=16 (all rows live)

Grid 16×24×1, block 32 (one wave per workgroup). `wave_instructions`
and the 7-family split from the plugin logs; `wall_seconds` is host
simulation time, not a latency claim.

| s_eff=256 | base | variant | delta |
|---|---:|---:|---:|
| workgroups | 384 | 384 | 0 |
| waves/workgroup | 1 | 1 | 0 |
| wave_instructions | 6,810,240 | 6,709,240 | −100,992 (−1.5%) |
| scalar | 3,360,768 | 2,376,960 | −983,808 |
| vector | 1,048,320 | 1,932,288 | +883,968 |
| **global** | **397,056** | **298,752** | **−98,304 (−24.8%)** |
| control | 2,004,096 | 2,101,248 | +97,152 |
| vgprs / sgprs | 24 / 128 | 24 / 128 | 0 |
| wall (host sim, s) | 0.459 | 0.518 | — |

| s_eff=128 | base | variant | delta |
|---|---:|---:|---:|
| workgroups / waves/wg | 384 / 1 | 384 / 1 | 0 |
| wave_instructions | 3,467,904 | 3,416,064 | −51,840 (−1.5%) |
| scalar / vector | 1,689,600 / 556,800 | 1,197,312 / 998,400 | −492,288 / +441,600 |
| **global** | **200,448** | **151,296** | **−49,152 (−24.5%)** |
| control | 1,021,056 | 1,069,056 | +48,000 |

The global-memory delta is exactly the removed second traversal:
384 waves × 256 (or × 128) scalar pm loads = 98,304 (49,152). Per-wave
global loads: 1,034 → 778 (s_eff=256); composition check — base
1,034 = 3×256 partial loads + 256 po + 6 (info live/pos, sink, gate,
qw store, mv store); variant 778 = 3×256 + 6. The instruction total
moves little (−1.5%) because the rescale mul/adds the merge needs are
vector ops that replace removed scalar pass-1 ops; **the quantity this
change is supposed to move is the global-memory count, and it moves
exactly as designed (−24.8%)**. That is the traffic the 39 µs floor
argument (audit Q3: two traversals over 12.58 MB = 25.2 MB at 640 GB/s
against 75.8 µs measured) prices.

## Re-running the emulator side (commands)

```bash
BRIDGE=[project-home]/projects/lean-kernel/scripts/rocjitsu-qual/loom-bridge
ABL=[project-home]/projects/inkling/tools/c2/ablation
LOOM=[user-home]/loom-0.3.0/.venv/bin/loom-compile   # 0.3.0 = production
QUAL=[user-home]/rocjitsu-[ci-host]

python3 $ABL/make_cmb_merge.py --selftest
python3 $ABL/make_cmb_merge.py $WORK [project-home]/projects/inkling/tmp/reproduce/guarded.loom
$LOOM <base.loom>    --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@g_ink_attn_combine --output=$WORK/base/kernel.hsaco
$LOOM $WORK/llm.cmbmerge.loom --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@g_ink_attn_combine --output=$WORK/variant/kernel.hsaco
python3 $ABL/cmb_merge/gen_cmb_bridge.py $WORK/base    0 --hsaco kernel.hsaco
python3 $ABL/cmb_merge/gen_cmb_bridge.py $WORK/variant 0 --hsaco kernel.hsaco   # + sliding=1 runs
QUAL=$QUAL bash $BRIDGE/run_bridge.sh $WORK/base    $WORK/base/spec.json    600
QUAL=$QUAL bash $BRIDGE/run_bridge.sh $WORK/variant $WORK/variant/spec.json 600
python3 $BRIDGE/extract_counters.py $QUAL/guest/plugin-out g_ink_attn_combine
```

The i32 launch arg (`%sliding_arg`) is passed as an `index` spec slot
(low dword); verified empirically — sliding=0 vs 1 outputs differ by
47,887/49,152 code bytes exactly as s_eff 256 vs 128 predicts.

## Measurement plan — the card window (pre-registered)

Hold fixed: A = deployed `3037bff8…`, B = variant `d4b98b13…` (20-line
diff, one kernel). Card: [gpu-host] R9700 `0000:64:00.0` (the Inkling card),
quiet; same serving binary, same driver; drain → stop → measure →
restore per run, evictions recorded (campaign convention, §27.6/§27.7).

Shape (matches §27.3 for direct comparison): depth 184,000, fp8 KV,
C=256 geometry, t=16, L=4 live rows (`make_cmb_live.py`, the audit's
12.58 MB / 39 µs-floor shape), full 1024-key window. Two launches:
`sliding=0` (full attention, s_eff=256 — the 75.8 µs case) and
`sliding=1` (SWA, s_eff=128 — the 42.8 µs case).

1. **Offline gate first (no GPU):** compile both programs'
   `g_ink_attn_combine` to gfx1201 HSACO under 0.3.0 (done above —
   both compile, identical register footprint); run the campaign's
   `c25_cmb` oracle case (make_cmb.py fixture, fresh seed) against B:
   per-code-byte max_distance ≤ 1 and meta atol/rtol vs the same f64
   references A checks against.
2. **Paired per-launch timing:** per-launch device time of
   `g_ink_attn_combine` at each of the two sliding values, median of 5
   replays per run (campaign convention), 3 paired runs per program,
   interleaved A1 B1 A2 B2 A3 B3 (the card cycles between runs).
   Six paired deltas per sliding value.
3. **Control in the same runs:** per-launch time of
   `g_ink_attn_split_swa_span` (untouched by the patch) — any movement
   there is environment, not kernel. Also record the L=1 combine as a
   cross-check (§27.3's 75.8 µs reproduces to ≤0.9% across days).
4. **Decision rule (pre-registered; the audit's Q3 falsifier is
   "< 1.3x → drop"):** per sliding value, ratio = A/B on the paired
   medians:
   - **WIN**: mean ratio ≥ 1.30 (≈ ≤58.3 µs from 75.8 µs) with ≥4 of 6
     pairs ≥ 1.25, and the control kernel within ±2%. Expected under
     the audit's 45-55 µs prediction: 1.38-1.68x.
   - **NEUTRAL (1.00-1.30)**: do not deploy — the effect is inside the
     pair noise (§27.3 spreads were 2.7-4.9%).
   - **REJECT (<1.00, or any pair <0.90)**: drop the variant.
5. **End-to-end sanity (corroborate, not decide):**
   `throughput_ladder.py` at the 195,424 rung. Expected magnitude if
   WIN: (25-30 µs × 8 full + 20-25 µs × 40 SWA) ≈ 1.2-1.4 ms per
   4-session step — ~4% of the 30.5 ms step, above the ~2% day-over-day
   drift band, so the ladder should be able to see it.

## Notes for the window

- The variant's per-launch time should land 45-55 µs (audit Q3's
  single-pass prediction) if the floor argument holds; the emulator
  cannot say — it counts, it does not model latency (docs/19 §4).
- If the window measures NEUTRAL, the read-once structure is still the
  substrate for the audit's two-level tiled option (4 WGs × 64 partials
  + 4-way merge2, predicted 25-30 µs) — which needs an ABI change and
  is a different program, not this one.
- `g16_ink_attn_combine_listed` carries the same two-loop structure at
  C=16; if that family is ever enabled it gets the same transform.

## Result — card window, 2026-11-25 (RESULTS.md §30)

Pre-registered plan as written; A = `3037bff8…`, B = `d4b98b13…`, card
`amdgpu://GPU-df296ae94fa9916a`, 184,000 depth, C=256, t=16, L=4 live rows,
full 1024-key window, 3 interleaved pairs, median of 5 profiled replays per run.

| pair | A s_eff=256 µs | B s_eff=256 µs | A/B | A s_eff=128 µs | B s_eff=128 µs | A/B | control Δ |
|---|---|---|---|---|---|---|---|
| r1 | 77.600 | 64.240 | 1.2080 | 40.520 | 34.120 | 1.1876 | +0.18% |
| r2 | 77.280 | 63.680 | 1.2136 | 40.680 | 34.040 | 1.1951 | −0.57% |
| r3 | 77.200 | 64.280 | 1.2010 | 40.760 | 34.240 | 1.1904 | +0.79% |

Mean of six paired ratios **1.1993** (per value: 1.2075 / 1.1910) → **NEUTRAL,
not deployed**. Control kernel within ±0.8% in every round. Oracle (expectation-gated,
before timing) passed on A and B, all four shapes: B's 8-bit codes are bit-exact at
s_eff=256 on both shapes and at most 1 code byte / 1 meta step off at s_eff=128.

Why not 1.38–1.68×: the audit's 39 µs roof priced two traversals of the 12.58 MB `po`
working set, but pass 1 reads only `pm` (98 KB at L=4); `po` is read once in both
versions. The measured 13.3 µs is the removed serial second traversal on a
latency-bound launch (~165 GB/s effective, not the 640 GB/s roof). B lands at
63.7–64.3 µs, not the predicted 45–55 µs. The two-level tiled option (4 WGs × 64
partials + 4-way merge2) remains the audit's real lever; this read-once structure is
its substrate, and the variant retires the two-traversal claim at a measured cost.

Provenance: results `[user-home]/c2/cmbmerge/results/` on [gpu-host] (A0_oracle,
B0_oracle, A1–A3, B1–B3, pair_master.log), compile gate `compile-gate/`, variant
`llm.cmbmerge.loom` (`d4b98b13…`). Service restored to `3037bff8…` (new PID,
sha256 re-verified, model ready, completion OK). Card time 2 m 32 s.
