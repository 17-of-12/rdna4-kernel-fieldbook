# KERNEL-SPEC — flash2 attention, verified against source (2026-11-22)

Scope: `work/llm.new.loom` (sha 10d92c99e9241270) and `tools/kernels/g_ink_attention_flash2_*.loom`.
Every claim below was checked in source; line numbers are the `_rdna4` twin unless noted.

## Verified dispatch facts (these overturn two working assumptions)

1. **ts2 only runs at `t >= 64`.** `%gemm = index.cmp uge, %t, %c64` (llm.new.loom:52822) guards the
   block containing `template.apply<@sel_f2_1_g_ink_attention_flash2_ts2>` (54516).
2. **Production decode (t=16) uses a different kernel, already split-K over keys.**
   The else-branch is `%single` (t==1, unreachable: ABI floor is `multiple_of 16`, 16..8192) then
   `kernel.launch @g_ink_attn_split_span[%spans]` (54525), whose config is
   `workgroups(%spans, 8, 64) workgroup_size(96,1,1)` (23797-23804) — **64-way split over the key
   dimension**, 512 workgroups for one span of 16 tokens.
3. ts2's own geometry is `workgroups(tokens/16, 8, 1)` x 192 lanes (ts2_rdna4.loom:5,7), 32-query
   owner tiles (first_slot/owner 93-98, live1 114-115, pos_last 130-132).
4. Static: ts2_rdna4 is 207 VGPR / 18,944 B LDS / 43% occupancy (VGPR-limited, 15 VGPRs from the
   next tier); the three LDS-bound twins are 18,944 B / 31% (PROFILE-STATIC.md §2).

## Consequence for the C2 numbers

The C2 "decode" row measured **ts2 at t=16**, which nothing launches at decode. Its bytes are still
valid as a proxy (one 16-token tile reads each key once: 0.754 GB at 184K, amp 1.0), so 14.9 ms/step
is a fair estimate of *the KV bytes a decode step must read*, but it is **not** a measurement of the
kernel that production runs. `g_ink_attn_split_span` and `g_ink_attn_combine` are unmeasured.

## H1 — REFUTED: "decode runs 8 workgroups and needs split-K"

Decode already has 64-way split-K. There is nothing to add there. Split-K on the ts2 family would
only raise parallelism for the `t>=64` path (chunked prefill and batched decode), and it cannot reduce
bytes: S disjoint segments still sum to one walk per owner tile. Expect flat wall-clock; value is tail
latency under co-tenancy only. **Deprioritised.**

## H2 — CONFIRMED: prefill re-reads KV 32-64x

Each 32-query owner tile walks the whole key span `[key_low, pos_last]` (144-145), in 32-key tiles
(146-151, loop at 258). A 2,048-token prefill is 64 owner tiles → 64 full walks → the measured
32.5x at 2,048 depth rising to 63.6x at 184K (RESULTS.md §13).

But **split-K does not fix amplification** (bytes invariant). The levers are: walks per token
(32-query tiles, already the in-tree maximum), bytes per key (fp8 KV, already shipped), or
cross-tile key sharing (persistent-CTA rewrite, a separate project).

## REJECTED: query tile 16→64

Arithmetic says it loses. 64 queries forces two tile-pairs per subgroup: Q frags 16 x vector<8xf16>
(64 VGPR) + O frags 16 x vector<8xf32> (128 VGPR) + transients ≈ 330-380 VGPR against a 49,152-VGPR
file → 4 slots (25% occupancy, down from 43%). Net: (1/2 walks) x (2x per-tile time) x (4/7 slots)
= 0.57x, i.e. **~1.7x slower**. The 16→32 step is already implemented via owner pairing; there is no
16→64 win here.

## What to measure next (this is the actual work)

1. **`g_ink_attn_split_span` + `g_ink_attn_combine` at t=16**, depths 54K and 184K. This is the
   production decode attention. If it is not ~14.9 ms at 184K, the C2 attribution is wrong and the
   decode bottleneck is elsewhere.
2. **The GEMM/MoE twins** (C2.5, never authored). Deep decode is ~29 ms/step while Flash2's byte
   proxy is 14.9 ms, so roughly half the step is unaccounted for — presumably weight streaming and
   expert GEMMs. Until that is measured, any kernel work is aimed blind.
3. **Re-run C2 on the fp8 package.** C2 measured the f16 program; production serves the fp8kv fork,
   whose KV reads are half the bytes (fp8 prefill demand 47.97 GB → ~24 GB at 184K).
4. Optional cheap experiment: the ts2 207→192 VGPR diet. Predicted to convert poorly because the
   kernel is HBM-bound at 50.7 GB/s, but it is one transform and the compiler states the target.

## Silent-failure modes to gate on (when a transform is finally tried)

Segment boundary off-by-one; stale partial reads when the combine recomputes a smaller `s_eff` than
the producer; sink double-count (sink must live only in segment 0's `(m,l)` init); wrong `seg>0`
init (`(-3e38, 0)` not `(sink, 1)`); ragged tile edges. Tolerances stay at the C2 gate
(atol=rtol=0.008, 0.004 small shapes) — far below the fp8 floor (rel-L2 3.825e-2, KL 0.003043).
