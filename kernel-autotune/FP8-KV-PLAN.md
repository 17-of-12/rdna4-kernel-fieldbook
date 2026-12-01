# FP8 KV for Inkling-2-Mini on gfx1201 (4 x 192K target)

Status: plan accepted 2026-11-21. Owner: agent. Card: R9700 0000:64:00.0 only.
Goal: 4 concurrent rows x 196608 context on one 31.86 GiB card, by storing the paged KV as
unscaled f8E4M3 instead of f16. 32 KiB/token -> 16 KiB/token on the part that scales with context.

## Why this is the right lever (measured, not assumed)

- Loom f16 today: 32 KiB/token = 8 full-attention evaluations x 4 KiB f16. The 40 windowed
  evaluations already cost a fixed 1024-token window, so fp8 halves exactly the scaling part.
- Full population arithmetic: weights 16.4 GiB + KV 12.0 GiB (4 x 192K at fp8) = 28.4 GiB of
  31.86 GiB usable, leaving ~3.4 GiB for workspace. That is the binding unknown, hence Step 0.
- llama.cpp (rejected): measured 23.9 tok/s decode and ~100-110 KiB/token at q8_0 on the same card.
  Radiance (alternative, not chosen): has fp8 KV and the right primitives but no Inkling
  architecture plugin; a full model port is a larger bet than 4 kernels.

## D1 - compiler facts (verified from /tmp/hrx/loom source)

- `f8E4M3` scalar type exists; `scalar.fptrunc` to f8E4M3 saturates to +/-448 and preserves NaN
  (OCP-fn encode semantics). `vector.extf` / `vector.fptrunc` are the lanewise forms.
- gfx1201 (descriptor set amdgpu.rdna4m.core) has native FP8 conversion rows:
  V_CVT_F32_FP8, V_CVT_PK_F32_FP8, V_CVT_PK_FP8_F32, plus V_WMMA ... FP8 (16x16x16).
- Design still dequantizes to f16 on load and keeps f16 WMMA: gfx12 FP8 WMMA needs both operands
  fp8 and Q is live f16; there is no mixed f16 x fp8 WMMA.
- Every e4m3 value is exactly representable in f16 (4 exp bits subset of 5, 3 mantissa bits subset
  of 10). This is why the read-path oracle can demand bit-identical output.

## D2 - scope (measured from work/llm.spliced.loom)

Paged pool (16 planes x 2048 B, @g_kv_offset line 10) is touched by:

Writers (3): g_ink_kv_prep_store (l.23272), g_ink_kv_prep_store_lv (l.85995),
g_ink_sconv1_dyn_kv_prep_store (l.21774).

Readers (10): flash2_ts2 (+_rdna4, 2 sites each), flash2_partial (+_rdna4, 6 sites each),
g_ink_attn_split (l.23343), g_ink_attn_direct (l.23681), g_ink_attn_split_span (l.23797),
g16_ink_attn_split_listed (l.31047).

NOT touched: flash2_swa, flash2_partial_swa (+twins) and all *_swa ring kernels read only the
per-row SWA ring, zero g_kv_offset calls. The drafter (g_dsp_*) uses its own 2-plane f16 region -
keep it f16 by adding a NEW @g_kv_offset8 (1024 B) instead of editing @g_kv_offset.

## D3 - package fork, never in-place

New immutable package `Inkling-2-Mini-fp8kv`, content-addressed. The gfx1151 production package is
never touched. Inside the fork the base (rdna3) ts2/partial kernels are converted too so the fork is
target-consistent; fp8 extf lowers on gfx11 via the software decode plan.

## D4 - scale choice: unscaled e4m3, zero extra bytes

The write path already preconditions the values: K is scaled by min(22.627/||K||2, 1), V is
multiplied by rsqrt(mean(V^2)+eps). So K elements are O(2) with a hard bound of 22.627 and V has
unit RMS - both far inside e4m3's 448 ceiling and above its 2^-9 subnormal floor.
Compared with a per-plane-per-token fp32 scale (+64 B/token, a 17th plane or an in-plane header that
breaks the view<8x32x4> arithmetic, plus a scale gather per key in every reader), unscaled buys the
same accuracy here. Fallback if the K/V histogram surprises us: per-plane-per-token scale.
Gate: confirm >=99.9% of |K|,|V| elements fall in [2^-6, 448] on real prompts during the spike.

## D5 - geometry

storage.loom: %kv_position_bytes 2048 -> 1024; geometry %block_bytes 32768 -> 16384; plane_count
stays 16; draft region unchanged. Engine derives capacity_tokens = memory_bytes / 16384, so
2,031,616 tokens at 31 GiB - under the kernels' %pool ceiling of 2,097,152. HARD RULE: the fp8
package must never be served above memory_bytes=32gib. Slabs: 196608 = 12 x 16384, so 4 rows tile
exactly (48 x 256 MiB, overshoot <= 1 slab).

## D6 - does 4 x 192K fit?

KV: yes (12.0 GiB, exactly today's 2 x 192K footprint). Total: conditionally - workspace is the
binding constraint. At prefill_capacity=8192 a 4-row deployment does NOT fit (28.4 + >=6 GiB).
It fits only if 4-row workspace + state <= ~3.4 GiB, which needs prefill_capacity 2048-4096 and
cache_target_bytes=0 (giving back part of the prefix-cache turn-latency win, explicitly).
draft_depth must stay 0. Step 0 measures this before any kernel is edited.

## Execution steps

Step 0 (config only, no kernels): serve the existing f16 package as deploy-probe-4x96k.json -
rows=4, max_sessions=4, context_capacity=98304, prefill_capacity 8192 then 4096 then 2048,
memory_bytes=31gib, draft_depth=0, continuation_epochs=1, cache_target_bytes=0. Populate 4 sessions
to ~90K each, record /v1/status workspace_committed_bytes, retained, peak. 4x96K x 32 KiB = 12.0 GiB
KV = the exact fp8 4x192K byte budget, so this is a faithful rehearsal.
Decision rule: viable iff measured 4-row workspace+state <= 3.4 GiB at some prefill_capacity.

Step 1 (spike, half a day): ts2 twin only. Copy to work/fp8/kernels/..._ts2_fp8spike.loom, add
@g_kv_offset8, change the 2 pool read sites to view<8x128xf8E4M3> + vector<16xf8E4M3> load +
vector.extf to f16 (fall back to extf->f32 + fptrunc->f16 if the verifier rejects). LDS staging and
all fragment operands stay f16. Gate: loom-link full file, loom-compile --target=gfx1201
--compile-report=details, negative control (base ts2 for gfx1201) must still fail AMDGPU/023.
Fail modes: verifier rejects f8 view/load, LOWERING/036 on extf, software-decode explosion, spills.
Numerical check: seeded fixture, fp8 arena vs f16 arena, assert BIT-IDENTICAL (e4m3 subset-of f16),
boundary key counts 0/1/31/32/33/63/64/65/127/128/129/1023/1024/1025.

Step 2: geometry (storage.loom) + @g_kv_offset8, verify /v1/status capacity_tokens doubles.

Step 3: write path - 3 writers encode with vector.fptrunc; 16 planes/token (8 fslots x K,V), no scales.
Fix the misleading %layer assume range 0..47 -> 0..7.

Step 4: remaining readers - partial (+_pt tails), base ts2, and the 4 decode readers
(g_ink_attn_split, g_ink_attn_direct, g_ink_attn_split_span, g16_ink_attn_split_listed).
New fail-closed transform work/fp8/gen_fp8.py in the style of flash2_rdna4.py; it must assert zero
substitutions inside swa/drafter bodies.

Step 5: gates. A: read-path bit-exact on all readers. B: quantization error on the same fp8 kernel
with quantized fixtures (rel-L2 <= 2e-2, max-abs <= 5e-2). C: end-to-end A/B vs f16 at 8K/64K/192K,
KL(f16||fp8) mean <= 0.02 nats, p99 <= 0.1, top-1 agreement >= 98%, plus 15/15 needle recoveries at
192K. Promotion also requires matched-depth 2-row decode KPI regression <= 5%.

Step 6: deploy-inkling-4x192k-fp8.json (rows=4, context 196608, prefill_capacity from Step 0,
cache_target_bytes=0, draft_depth=0). Verify 4 concurrent sessions to 192K, isolation, prefix reuse
on fp8 pages, page-boundary positions, release/re-admission.

## Risks (top 5, each with its cheapest early signal)

1. fp8 load/extf does not legalize for gfx1201 -> Step 1 compile gate, half a day.
2. Silent numerical corruption (packing, fn vs IEEE, offset math) -> Gate A bit-exact, minutes.
3. 4-row workspace eats the freed KV bytes -> Step 0 probe, before any kernel edit.
4. Quality regression that grows with depth -> Gate C KL at 64K before 192K; needle backstop.
5. Geometry/assume mismatch (capacity_tokens > 2,097,152 ceiling; page-copy still 32768 B) ->
   /v1/status arithmetic check + 4-agent reuse-correctness probe before promotion.

## Incidental findings to file

- BASELINE.md is referenced by TODO.md and SKILL.md but does not exist at either path; the frozen
  hashes live only in TODO.md prose. Reconstruct before promotion gating.
- SKILL.md says "Loom has no KV quantization" - that conflates published package declarations with
  engine capability. The compiler has fp8 storage and conversion for gfx1201. Correct after this
  project; until then the skill misleads planning.
- g_ink_kv_prep_store's %layer assume is range 0..47 but only fslot 0-7 are passed. Cosmetic.
