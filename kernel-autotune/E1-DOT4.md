# E1 card plan — fp8 packed-dot decode attention (v_dot4_f32_fp8_fp8)

**Variant:** `e1dot4` on the deployed `moe_pad` program.
Base sha256 `472c4e015ad0d6ef…` → variant sha256 `ed3412fd73fd8625…`
(`llm.e1dot4.loom`, 5,814,633 B; reproducible via
`tools/c2/reproduce_program.sh <out> e1dot4`, pin `WANT_E1DOT4=ed3412fd73fd`).

**Change (per kernel):** the per-key QK inner path in `g_ink_attn_split`,
`g_ink_attn_split_span`, `g_ink_attn_split_span_l1` goes from
`extf(4xf8E4M3)→f32, 4-term v_fmac dot` to `Q e4m3-quantized once per
token-head, 1× v_dot4_f32_fp8_fp8` (scale applied after the subgroup
reduce, in f32). The V side is unchanged (P is f32; no packed f32×fp8 op
exists). Measured codegen delta per key per lane, FAR path:
`−4 v_cvt_pk + 1 v_dot4 − 4 v_fmac → 1 v_dot4` (split kernel: 24 fmac→16,
8 cvt→4, +2 dot4 across near/far; span: 96→64 fmac, 8→4 cvt, +8 dot4;
L1: 32→16 fmac, 24→12 cvt, +6 dot4 — the remaining cvt/fmac are the
unchanged V path and the 16-fmac rel-bias dot, which E1 does not touch).

`v_wmma` (the real fp8 WMMA) is **not** expressible in Loom 0.3.0
(fragment.load with fp8 payloads is rejected by the AMDGPU source-to-low
contract on gfx1201/gfx1250; f16 lowers fine). This variant is the
"cheaper convert / packed dot" half of E1 and the only expressible form.

## What to time

Metric: **per-launch device p50** (median device time across the launches
of a replay) on the R9700 (gfx1201), through the existing oracle-gated
`measure_span.py` protocol (entry gates, 5 device replays, non-diagnostic
expectations, production drained and restored around each run).
Measured replay spread on this harness is ≤ 0.2 % (dec184000) to 3.6 %
(par2048) max-min over 5 runs.

Primary shape (the kernel production 4-span decode actually dispatches,
tokens == spans):

- `g_ink_attn_split_span_l1`, **4 spans × 1 token at depth 184,000**
  (positions 183,999 each), layer slots 0 and 5, identity page map and
  per-row random page map.

Secondary shapes (same protocol):

- `g_ink_attn_split`, t==1, pos 183,999 (single session, 256 splits);
- `g_ink_attn_split_span`, 4 tokens in one span at 183,996–183,999.

Context for the expected regime: at 184 K the kernel streams
184,000 keys × 2,048 B (K+V planes) = 377 MB per span ≈ 1.5 ms at a
250 GB/s roofline, while measured attention occupies ≈ 50 % of the
18.5 ms/step decode (≈ 9 ms) — so the kernel runs well off the pure
bandwidth roofline and per-key ALU relief is at least partly exposed.

## Control

The deployed base program (sha256 `472c4e015ad0…`), identical inputs
(deterministic seeds, same page maps, same depths), identical harness and
replay protocol. Base numbers from the existing 184 K baseline sweep are
the reference; a fresh base re-measurement on the card day is mandatory
(harness drift check) and must agree with the stored baseline within the
measured replay spread before the variant numbers are read.

## Pre-registered rule

1. **Numerical arbiter first** (the docs/23 184 K gate, task pre-
   registered for E1): mean KL vs f16 KV **≤ 0.0035** and top-1
   agreement **≥ 99.5 %** over 184,000 tokens of hard text. The fp8-KV
   baseline is 0.00304 / 99.72 %; E1 adds a *new* Q-side e4m3
   quantization (the baseline did not have one), so the score noise
   grows by roughly √2 and the expectation is **≈ 0.005–0.007, i.e.
   expected to FAIL**. The bridge diff runs (below) bound the local
   numerical difference on identical inputs; the 184 K gate is the
   arbiter, not the bridge.
2. **Performance:** the variant is performance-positive iff per-launch
   device p50 improves by **≥ 5 %** (above the ≤ 3.6 % harness noise)
   on the primary L1-4-span shape; secondary shapes reported but not
   decisive.
3. **Decision:**
   - KL gate fails → **REJECT** regardless of speed (expected outcome);
   - KL gate passes and speed gain < 5 % → **REJECT** (risk without
     reward);
   - both pass → candidate for the serving-deploy gate (a separate
     step; the program hash changes and deploy is not implied by this
     card).

## Register pressure (loom-compile `--compile-report=details`, gfx1201)

| kernel | ver | sgpr | vgpr | lds | peak live | spills | occ % | limiting |
|---|---|---|---|---|---|---|---|---|
| g_ink_attn_split | base | 38 | 56 | 0 | 72 | 0 | 100 | max_waves |
| g_ink_attn_split | var | 36 | 52 | 0 | 69 | 0 | 100 | max_waves |
| g_ink_attn_split_span | base | 53 | **148** | 0 | 163 | 0 | **56** | **amdgpu.vgpr** |
| g_ink_attn_split_span | var | 53 | **132** | 0 | 148 | 0 | **62** | amdgpu.vgpr |
| g_ink_attn_split_span_l1 | base | 35 | 66 | 0 | 76 | 0 | 100 | max_waves |
| g_ink_attn_split_span_l1 | var | 35 | 60 | 0 | 73 | 0 | 100 | max_waves |

No LDS in any variant (no `ds_*` instructions in any disassembly; the
subgroup reduce is VALU/DPP). Zero spills in all six.
The span kernel is the interesting one: in the base it is **vgpr-
limited at 56 % occupancy**; the variant's 16 fewer vgpr raises it to
62 % (+10.7 % relative occupancy) — a real, measurable headroom gain
independent of the per-key ALU delta. The L1 and split kernels stay at
100 % occupancy in both versions (max_waves-limited); for them only
the ALU delta applies.

## Expected gain class

Per-key ALU on the FAR path (the ≥ 99 % of keys at 184 K) drops from
~12 QK-side instructions to ~1 (V-side and rel-bias fmac unchanged),
i.e. roughly **−20 % of inner-loop ALU**. If the kernel is
memory-traffic-bound at 184 K the gain is ≈ 0 %; the 6× gap between the
1.5 ms roofline and the ~9 ms measurement means some ALU/latency slack
is exposed. Per shape:

- **L1-4-span (primary):** occupancy unchanged (100 %); class
  **0–5 %** on the kernel.
- **span-4tok (secondary):** the 56 %→62 % occupancy uplift plus the
  ALU delta; class **5–15 %** on the kernel — this is where the variant
  should show.
- **split t==1 (secondary):** occupancy unchanged; class **0–5 %**.
- End-to-end (attention ≈ 50 % of the step): **0–7.5 %** tok/s, with
  the span-shape number being the interesting one.

Anything measured above the class is worth a follow-up investigation,
not a surprise.

## Consequence for the proof surface

The Lean Reader already refuses both the base and the variant at the
op/type level: `f8E4M3` is an unmodelled type (docs/09 §11.3), and the
attention bodies are refused on `vector.load`/`vector.store` fragments,
`vector.dotf<reassoc|contract>`, `scf.for`, and symbolic-sized
`buffer.alloca` (docs/09 §11.6 — the bounded certificate profile's
geometry also cannot express these kernels' fixed 96-thread / ×8-grid
launches). The variant adds one more unmodelled op name
(`vector.dot4f8`, refused like `vector.dotf` at the op level) and an
fptrunc into the unmodelled f8E4M3. Consequence, stated not as
objection: **E1 changes nothing about the proof surface — the deployed
fp8-KV kernel and its E1 variant are both outside it today, and
admitting either requires the same bounded-profile and op-surface
extension.** The WMMA form, had it been expressible, would have been
equally outside it (`vector.mma` unmodelled).

## Verified so far (this session)

- Feasibility: `vector.dot4f8<fp8fp8>` lowers to real
  `v_dot4_f32_fp8_bf8` on gfx1201 (probe `fe1_dot4f8`); the fp8→f32
  convert half (`v_cvt_pk_f32_fp8_e32`, no f16) is **already** the
  deployed codegen — nothing to change there.
- Patcher: `tools/c2/ablation/make_e1_dot4.py` (fail-closed: base sha
  pin, per-kernel section-scoped substitution counts, selftest).
- Bridge validation, base vs variant on identical inputs (R9700):
  `split-p128`, `split-p2048`, `span-4tok` (near/causal/rel-bias),
  `span-far` (2,004 keys, s_eff 251), `l1-4sess` (4 spans, mixed depths,
  full-page far unroll) — all gates pass: zeroed/no-key regions
  bitwise-identical to base (the patch does not touch them), no NaN/Inf
  introduced, live-region diff bounded (pm max_abs ≈ 5.5 at 2048 keys,
  max_rel ≈ 2.0 — the Q-quantization signature; see
  `scripts/rocjitsu-qual/artifacts/loom-bridge/e1dot4_3k-*_diff.json`).
- Independent f32 reference model (`[user-home]/e1/ref_span.py`)
  reproduces the BASE emulator output on all span/L1 shapes with 0
  mismatches (24,576 (hd,tok,sp) cells each), validating the input/
  addressing/chunking model the diff gate relies on.
- Instruction evidence: `llvm-objdump -d` on both HSACOs per kernel:
  the variant's QK path is the real `v_dot4_f32_fp8_fp8` (split: 2,
  span: 8, L1: 6 across the unrolled paths); the K-side
  `v_cvt_pk_f32_fp8_e32` count halves (split 8→4, span 8→4, L1 24→12 —
  the remainder is the unchanged V path); fmac per key drops 24→16 /
  96→64 / 32→16. The `extf`-to-f16 chain was never in this codegen to
  begin with (the deployed decode already uses the direct fp8→f32
  pair convert) — the removed chain is the f32 QK fmac group, replaced
  by the packed dot.
- Reproducibility: `tools/c2/reproduce_program.sh <out> e1dot4`
  rebuilds the whole pinned chain and prints
  `ed3412fd73fd86257008c12d475a9653d1197af72fe6f470c7f3a44ef0f56c46`
  (5,814,633 B); `WANT_E1DOT4=ed3412fd73fd` in the script (inkling
  commit `47e01d7`).

The performance measurement itself (section "What to time") is the
remaining card work: it needs the drained-production `measure_span.py`
run, which is scheduled, not done.

## Outcome (2026-11-27, card window `e1dot4-kl` — full log: RESULTS.md §43)

Measured on the CURRENT live program pair (the card's original variant was
built on the pre-composite moe_pad program; the same three-site change was
re-applied to the live comb_l1 program by the pinned `e1dot4-live` step):
base = live 13762314b8c0, variant = 2979095889d8 (live + dot4f8 at the
three Q.K sites; `reproduce_program.sh` pin 2979095889d8).

- **KL gate (rule 1, the arbiter): PASS — bit-exact.** Full-model 184 K
  captures (360 positions up to 183,999) byte-identical for live vs
  variant, noise floor flat (all three captures
  sha256 e9a43ff7efef106c…). The e4m3 Q quantization is a bit-exact
  identity on the production pipeline (Q is e4m3-stored, dequantized for
  the f32 kernel path; the variant's fptrunc is the exact inverse) — the
  expected-FAIL prediction of rule 1 does not apply to this pipeline.
- **Performance (rule 2): NOT perf-positive on the strict pre-registered
  rule, borderline.** Same-day interleaved A/B (3 pairs x 5 replays,
  C=256, oracle-gated both arms, negative control rejected 6/6):
  identity-map primary s4deep_l1 −12.0/−13.6/−13.1% (all pairs pass, and
  above the 0-5% expected class); paged primary s4deepp_l1 −4.3/−5.2/−5.3%
  (median −5.18%; pair 1 is 0.7 pp below the line, inside the ~1.4% noise
  band). Strict rule (both primary cells, all pairs) → reject → **E1 is
  not a serving-deploy candidate.**
- The window also established an environmental fact: a −21% shift of ALL
  device times vs the 11-24 stored references, reproduced on the same
  program with the same protocol — GPU clock-state change (the card is
  pinned to max clocks as of 11-27), not harness drift. Stored device
  times predating 11-27 are not cross-day comparable; see §43.

## Follow-up on the above-class result (2026-11-27, RESULTS.md §45)

The identity-map L1 cells (−12 to −14%) landed far above this card's
pre-registered 0–5% class for the primary shape. §45 answers the
follow-up: the card's "250 GB/s roofline" premise was an achieved-rate
assumption, not a device limit — the R9700 DRAM peak is 640 GB/s and
the L1 kernel runs at 81–85% of it, i.e. DRAM-throughput-bound. On
gfx1201 the per-key global loads and the per-key VALU share the single
per-SIMD issue slot, so per-key QK ALU taxes the DRAM fill rate: the
dot4 removal lifts identity-cell fill from 84% to 97% of peak (the
whole −0.36 ms is captured as extra throughput), while the paged map
keeps a residual layout/latency component the ALU removal does not
reach (fill tops out at 85%; the paged premium over identity widens
from +4.5% in base to +13.6% in the variant).

**Corrected class for the L1 primary (supersedes 0–5%):**
identity/sequential map 10–15%; paged/random map 4–6%; one-deep
pos183999 2–4%. End-to-end (attention ≈ 50% of the step): ~3.5–7% tok/s
identity, ~2–3% paged. Production decode pages are block-allocator
interleaved across the C=256 sessions (structurally closer to the
paged fixtures than to compacted identity), so the paged cell is the
production-relevant one; the strict pre-registered verdict is
unchanged — NOT perf-positive, E1 not a serving-deploy candidate. The
identity-map exposure is real but layout-bound; it would matter if/when
the KV pool is defragmented toward identity order.
