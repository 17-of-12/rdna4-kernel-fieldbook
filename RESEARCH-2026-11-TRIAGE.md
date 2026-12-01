# arXiv window, 2026-10-01 .. 2026-11-30 - triage against Inkling on Loom/R9700

Scope: 46 queries against `export.arxiv.org/api/query`, all date-bounded with
`submittedDate:[202610010000 TO 202611300000]`, 680 unique hits, 19 of which were already cited in
`RESEARCH-2026.md` or `TODO.md` and add nothing new. Read: abstracts in full for the 34 shortlisted
below, plus the HTML of 2611.29092 where its position-encoding premise had to be checked against the
package we actually serve (that check is recorded in its entry).

Regenerate: `tools/research/arxiv_scan.py tools/research/queries-2026-10-11.json` (state is appended
per query with a 3 s gap; the compact index for this run is
`tools/research/arxiv-2026-10-11-index.tsv`). Our constraint set, unchanged: one R9700 (31.86 GiB,
gfx1201, no native MXFP4 matrix op, unscaled fp8 matrix path), Loom program we patch by text-exact
substitution, unscaled e4m3 KV at 16 KiB/token over 8 global planes + 40 windowed visits (window
1,024), 4 x 192K rows from a 1,835,008-token pool, 85.3 tok/s single-stream decode, 30.5 ms/step at
195K.

## Tier 1 - should change what we do

### 2611.29092 - One Million Tokens in 20GB: Calibration-Free 2-Bit SRFT KV-Cache Compression for Looped MoE Inference on Apple Silicon

2026-11-21 · cs.PF

**Same model, same KV geometry, different bet.** 2-bit far prefix + exact bf16 local window for exactly our 8 global visits: SRFT (orthonormal subsampled randomised Fourier transform) + Lloyd-Max, 2.000-bit V / 2.125-bit K, calibration-free, merged with the exact 1,024-token window and the learned sink by online log-sum-exp. 19.49 GiB and 9.52 tok/s at 1,048,576 tokens on a 32 GB Apple M6 (26.8 GB working set, 150 GB/s); 17.09 tok/s at 256K (3.36x bf16); quality: 3.06-bit is lossless (dPPL -0.007), 2.06-bit costs +0.130 PPL.
Also corroborates two things we did independently: bounded ring buffers for the 40 windowed visits (our SWA s32 z-extent) and that stock engines blow up by 64K tokens on this model.
Caveats before we copy it: (1) their win is capacity and bandwidth on a 150 GB/s unified-memory part; on the R9700 the deep rung is 30.5 ms/step of which fp8 KV streaming at 195,424 tokens is 16,384 B x 195,424 = 3.05 GB, about 5 ms at 600 GB/s, so a 4x denser far prefix buys roughly 3-4 ms, ~10-13% at depth, not 3.4x; the real prize is capacity (1,835,008 pooled tokens today, 786,432 in use at 4 x 192K, so 2-bit global planes would admit ~1M single-row or ~16 x 192K). (2) **CHECKED 2026-11-29: they call Inkling-2-Mini "hybrid NoPE", and the artifact we serve does not agree.** The paper states "no rotary position embeddings (NoPE) ... position is encoded by depthwise short convolutions (width 4) and a 1,024-token banded relative bias", and their legality argument depends on it: no RoPE means no rotating key dimensions, so a rotation-based code has no "rotary-offset collapse" (they measure F_off <= 0.41 bits, benign). Three verified facts from this host:
  - `[deploy-root]/Inkling-2-Mini/llm_config.json` (published package) and the fp8 fork both carry `rope_type = neox`, `rope_theta = 10000.0`, plus `inkling2.d_rel = 16, rel_extent = 1024, rel_clip = 8.0` - so banded relative bias **and** a rope config coexist.
  - the same config's `nope_layers` lists **all 48** logical layers, which reads as "no rope anywhere".
  - but the executing program launches `g_dsp_qk_rope` at 3 sites in both the published program (`[deploy-root]/Inkling-2-Mini/program/llm.loom`) and ours, and the kernel body (live line 41152 of `tmp/reproduce/live/llm.loom`) rotates both Q and K: `%fr = exp(ln(theta) * p); %an = pos * %fr; sinf/cosf`, guarded only by `if live` and `if is_q`. There is no rope-disable flag in the kernel.
  Resolution: the program rotates and our arm agrees with llama.cpp at KL 0.00387 on the same text, so in practice keys carry a rotary phase. Either the paper's NoPE reading is wrong for this checkpoint, or `nope_layers` is being ignored by the generator - that second case would be a port bug worth knowing about, and it is cheap to settle (fixed prompt at position ~5000, compare our logits against llama.cpp with rope on and off). Until it is settled, treat the SRFT scheme as **not drop-in**: a rotation applied to our keys has to commute with the existing rotary phase, which is exactly what Dual-QK (2610.09827, "bucket-relative RoPE") does, and their benign-F_off measurement does not transfer to a key tensor that is already rotating.
Action: the plane-correlation / residual-range capture our carried-over item 2 already asks for, now also recording the per-dimension energy profile of the rotated keys - that tells us whether a rotation-based code can carry a 2-bit budget on this model at all.

### 2611.30027 - Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them

2026-11-23 · cs.LG, cs.DC

The most transferable kernel paper of the two months. Three things we can use:
- **Overlap, not unrolling, is the win.** Their Hopper kernel overlaps a TMA producer warp with two compute warpgroups and lays the cache out at write time so decoded values feed the matrix cores from registers, reaching 67-75% of peak bandwidth; vLLM's NVFP4 path sits at 10-20% because load/decode/multiply serialise. That is the same lesson as our U4 unroll (8 loads before the first wait) applied to our e4m3 store-to-read path.
- **Mixed precision by layer index is a cheap quality lever.** In Qwen2-family models that collapse under FP8 KV, layer 0's key mean is almost entirely the key-projection bias; keeping layer 0 in BF16 restores FP8 KV. We have 8 global planes: keeping one in f16 costs +2 KiB/token (18 vs 16, -11% capacity) and may be the cheapest way to buy headroom for a coarser format elsewhere.
- **Bit-level accounting.** They count ALU instructions per element and issue budget per byte as the design constraint. We reason in launches and ms; adding "issue budget per byte" to our kernel notes would make our ablation results comparable to this literature.

### 2610.38981 - Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models

2026-10-28 · cs.LG, cs.AI

**Challenges a decision we already closed.** We killed MTP/speculative decoding on a modelled 0.93x ceiling, assuming verify cost grows with the union of activated experts across draft tokens. This paper measures 10 sparse MoE models and finds the verifying pass is governed by temporal overlap across draft tokens and by GPU execution dynamics, with L2 absorbing repeated reads of co-routed experts; fine-grained models (like our top-8 of 128 with 1,152-wide experts) deviate from the concave speedup curve in the favourable direction, and their IPF model predicts unique-expert counts from routing-overlap statistics to under 4% error.
Action: our 0.93x was a model with no measurement behind it. One paired measurement - verify 2 and 4 drafted tokens at 192K with a profiled expert union - settles it. This is the cheapest open question on the list.

### 2611.05150 - What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness

2026-11-03 · cs.DC

Independent corroboration of our kernel-count finding, on looped models specifically. Ouro/Huginn in an open engine: 5,689 small kernels per token are the real cost; fusing all loop submissions leaves throughput at 0.99x, but fusing the small kernels behind rounding fences gives 1.11-1.59x with 1014/1014 requests bitwise identical. Their method matches ours: grade every change from bit-exact to "needs an accuracy check", and refuse the approximate fusion that was no faster anyway (it missed a one-point GSM8K rule on 87 questions).
Use it as the external reference when we describe our bundle / normquant campaign: the same claim, same ordering, on a different card. Huginn's released defaults avoid dead KV slots and reuse prefix-cache pages for 1.77-3.16x - the same pair of wins as our deadcode/split work and cap8.

## Tier 2 - design inputs and corroboration

### 2611.34584 - Routing and Cache Retention for Multi-Turn LLM Inference: Theory and Implementation

2026-11-25 · math.OC

Cache-retention policy for multi-turn serving. Our prefix cache is a fixed capacity (`prefix_cache_capacity` 2 -> 8 in cap8, worth 122,880 cached tokens and 38.75 s -> 0.286 s TTFT) with LRU-style eviction. PARK replaces the count with a retention index ranked by expected reuse value per byte-epoch, and its controlled single-replica ablation is the number that matters to us: prior-prefix token loss 13.26% -> 2.17% versus LRU, +36.7% throughput. Cheap to try on our side because it is a policy over the existing 8 slots, not a kernel change - but at 8 slots and single-tenant traffic the headroom is small; treat as a small win, not a lever.

### 2610.09827 - Dual-QK: Sharp Queries and Flat Keys for Prunable 2-bit KV Caches

2026-10-07 · cs.LG

Legal rotation under RoPE, plus key-side pruning. Uses paired non-orthogonal query/key transforms so rotation can redistribute key outliers without dispersing query energy, with "bucket-relative RoPE" to keep low-bit accuracy over long context; 6.8x KV compression, 8.3x fewer KV reads, up to 3.75x decode at 128K in SGLang.
This is the paper to read if we go for a rotation-based format on the global planes (see 2611.29092) - it is the one that engages the RoPE conflict our geometry record raises.

### 2610.15384 - E8 Lattice Key Quantization for Low-Bit KV-Cache Compression

2026-10-11 · cs.LG, cs.AI

Better 2-bit format than scalar. E8 lattice vector quantisation for keys, k2v2, ~6x compression, and their scoring is table-based so no explicit codebook dequantisation sits on the attention path (throughput parity with scalar). Improves over scalar k3v2 in 80% of model/dataset/context settings.
If we ever go below 8 bits, lattice VQ is the more implementable of the two options: a 256-entry table lookup is exactly what 2611.29092's Metal kernel does too, and gfx1201 VALU is where our decode already struggles.

### 2611.03200 - CISA: Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention

2026-11-02 · cs.LG

Training-free chunk-indexed sparse attention, evaluated on **Inkling-Small** (a sibling of our model). One indexing query per KV group, fixed-size chunk selection, QShare reuses selections across adjacent queries in prefill. 3.0x decode speedup including all scoring/selection work at 1M tokens, 8.6x for near-end prefill queries; aggregate score within 1.5-2.05 points of dense on MRCR/LongBench-v2/GraphWalks/RULER.
This is the competing answer to the depth problem: instead of making each KV byte smaller, read 1/4 of the bytes. For us it needs a summary/index cache next to the KV planes and a selection step in the global-attention kernels - a real campaign, but it attacks the same 5 ms of KV streaming with a stronger multiplier than bit-shrinking, at a quality cost we would have to measure on our own workload.

### 2611.09722 - FOSCAR: Accelerating Decode Attention over 2- and 4-Bit KV Caches through Affine Folding

2026-11-06 · cs.AI

Affine folding: apply the quantisation scale/offset to the *other* operand or to the product instead of to each KV element, cutting scale-and-offset work by two orders of magnitude, plus bit manipulation to feed operands to tensor cores at 1 and 0.19 ALU per INT2 element; 3.36x (INT2) / 2.83x (INT4) over FlashInfer BF16 on H100.
Why it matters even though we are 8-bit: **our deployed cache is unscaled e4m3, so we have no per-value scale/offset to fold at all** - their entire bottleneck is one we designed out. Keep it as the reference for what we would need if we ever add block scales (which is the trap in most 2/4-bit proposals).

### 2610.38210 - GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices

2026-10-28 · cs.AI

Lossless KV compression that exploits BF16 exponent redundancy, fused reconstruct-on-the-fly attention, paged/incremental updates. Headline is 1.405-1.407x on BF16 - but the number we should read is **their low-precision result: 1.09-1.14x on FP8 E4M3 caches**.
That is the honest ceiling for lossless compression on our format: our e4m3 exp field is already doing the job. Anyone proposing "lossless KV compression" as a capacity lever for us should be quoted this number.

### 2611.32954 - LoomKV: Lossless KV Cache Compression from GPU Memory to SSD for LLM Serving

2026-11-24 · cs.AI

Lossless KV compression on both the GPU pool and the DRAM/SSD tiers, integrated with LMCache/vLLM. BF16 stored at 0.71 of raw across nine models, **FP8 KV at 0.85-0.87**; pool mode fits 1.31-1.34x as many GPU tokens with a fused decode kernel faster than FlashAttention-3.
Same reading as GAAC: the lossless ceiling on our cache is ~1.15x, so a fifth 192K row via lossless compression is possible but tight. The tier half is the more interesting part if we ever want more than 4 warm rows: the pool is 1.835M tokens but only 786K is resident at 4 x 192K, so the constraint is admission policy, not bytes.

### 2610.33076 - Double KV Cache Optimization on Apple Silicon: Block-FP4, Radial Quantization, and Fused Metal Kernels

2026-10-21 · cs.AR

Negative control worth citing. Five cache paths on an M5 Max: block-FP4, radial/PolarQuant, sequential composition, fused Metal kernel. Fused PolarQuant beats block-FP4 slightly (46.8 vs 41.5 tok/s); sequential FP4+Polar gives no additive benefit; and **at 32K and above every compressed variant collapses to 1.5-14 tok/s because the attention path still reconstructs the full cache**.
That is our METHODOLOGY lesson in someone else's paper: representation-level compression with an unfused read path is worthless. Cite it when someone proposes a format change without a decode kernel change.

### 2611.12634 - How Far Does Second-Order Linear Response Predict Quantization Mismatch? Pre-Registered Measurements on Five Language Models

2026-11-09 · cs.CL, cs.CR

Pre-registered measurement discipline for quantisation quality, and a number we can borrow: "changes in reduction order introduce a floor of 0.17-0.22 nats per sequence" for batch-invariant kernels (which ran at 0.55x throughput). Also: computing per-sequence gradients in bf16 caused fourfold prediction errors; fp32 in the backward half fixed it.
Two uses: it corroborates our own resolution-limit findings (the normquant2 -> normquant3 story), and it gives an external figure for how much of a KL delta can be pure reduction order - useful the next time a gate sits near the floor.

## Tier 3 - checked in detail, not applicable (with the reason)

### 2611.08363 - StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference

2026-11-05 · cs.LG, cs.DC

Precision streaming: keep low-bit resident, fetch refinement bits from host RAM/SSD, reuse across decode steps. Impressive numbers (2-bit weights + 2-bit KV raising Qwen3-8B AIME from 11% to 47.1%), but it is a multi-tier framework; our failure mode is not accuracy lost to low-bit, it is bandwidth at depth on one card with 28 GiB already resident. Not now.

### 2611.11319 - Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference

2026-11-08 · cs.AI

(eps, delta)-guaranteed attention approximation by keeping pivotal tokens plus a sketch on GPU and the full cache in host memory, fetching query-aware refinements when the error estimate demands it. Requires a CPU-resident full cache: we have no host tier wired into the Loom engine. Interesting for a future offload lane, not actionable.

### 2610.19026 - Joint Subspace Sparse Attention for Efficient Long-Context Decoding

2026-10-13 · cs.CL

Token-level sparse decode with a gather-free indexed-attention kernel that supports per-KV-head selections under the standard GQA layout; 6.43x decode at 128K on B200. Kernel is the same shape as 2611.03200 but trained/learned selection; if we go sparse, the chunk-indexed (training-free) route is cheaper to prove first.

### 2610.04753 - More Value per Key: Asymmetric Sparse Attention for Faster LLM Decoding

2026-10-03 · cs.CL, cs.AI

Asymmetric GQA - decouple key heads from value heads because sparse attention makes the QK step the bottleneck. Requires fine-tuning a pretrained model into the new head layout; our head counts come from the shipped checkpoint and the Loom program. Architecture, not serving.

### 2611.21998 - KV-LTM: Persistent Per-Session KV Caches as Long-Term Memory for Personal Assistants

2026-11-16 · cs.AI

Persistent per-session KV caches as long-term memory, with an analytic sizing table (31K-328K bytes/token per session depending on config). Useful as a capacity-cost reference for the "keep sessions warm" idea; its 0.34-3.6 TB/user-year figure is the reason it is a datacentre design, not a 28 GiB card design.

### 2611.09225 - Fused-Softmax for efficient quantized attention

2026-11-06 · cs.AI, cs.LG

Fused-Softmax folds softmax's dominant operations into the attention GEMMs, on AMD CDNA4 (MI355X), shipping in AITER; 2.1x MXFP8, 3.2x MXFP4 over BF16.
Checked properly because it is the only AMD-microscaling-attention paper of the window: it does not transfer. gfx12 has **no native MXFP4 matrix op** (`matrix_fp4_native_kind none`, loom-kb device/rdna4) and our QK path is unscaled fp8 anyway. Watch it for the CDNA-side ecosystem, not for us.

### 2611.23035 - Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels

2026-11-17 · cs.LG, cs.CL

Storing Gemma 4's K=V cache once - exact global-KV savings of 1.34-1.40x decode memory by storing one 640-value row read through two strided views. Elegant, and it would apply to us if Inkling shared the design, but it does not: Inkling's K is a separate projection with a norm clip and V is RMS-normalised per head. Their 37.5% saving has no analogue here. (The RMS-normalised V is exactly what 2611.29092 exploits instead.)

### 2611.30835 - The KL Divergence Is Never Negative, Except in PyTorch

2026-11-23 · cs.LG

CLT-in-PyTorch accuracy failures: over 85% of FP32 KL values have >1% relative error near 1e-7, 30% go negative, and "more precision is not the cure". Checked against our tooling: `tools/kl-depth2-compare.py` computes in numpy `float64` with a max-subtracted log-softmax, so the failure mode does not apply and our 0.00304 is not in the affected regime. Worth recording as a **do-not-optimise** note: replacing that float64 path with a torch float32 implementation would import this bug class for no measurable speed gain.

### 2611.21216 - MiSTiQ: MicroScaling Trellis Quantization for Extreme KV Cache Compression

2026-11-16 · cs.LG

MiSTiQ microscaling trellis quantisation for extreme KV compression - already in RESEARCH-2026.md's "read but not actionable" list. FP4/trellis family, no gfx1201 matrix path.

### 2611.26106 - AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling

2026-11-19 · cs.DC

AscMLA, FP4 for MLA decoding - already covered in RESEARCH-2026.md; not MLA, no FP4 matrix unit on gfx12.

### 2611.18972 - NVFP4-MLA: Unified FP4 KV-Cache Storage and Attention Computation for Multi-Head Latent Attention

2026-11-13 · cs.DC

NVFP4-MLA - already covered; same disqualifiers.

### 2611.09825 - BitDecoding-FP4: Native FP4 KV Cache Decoding via Algorithm-System Co-Design

2026-11-06 · cs.AI, cs.AR

BitDecoding-FP4 - already covered; same disqualifiers.

### 2610.21500 - When the KV Cache Is Slower Than the GPU: Scaling Remote KV Tiers for Context-Parallel Prefill

2026-10-15 · cs.DC, cs.LG

Remote KV tiers shared across engines for context-parallel prefill. Multi-node/multi-engine design; we are one card, one engine, one pool.

### 2611.07542 - FlashOffloading: Low-Latency KV Cache Offloading for Long-Context LLM Serving

2026-11-05 · cs.AI

FlashOffloading: low-latency KV offload for long-context serving. Requires a host tier and hardware-generation-specific transfer paths; same reason as above.

### 2611.22280 - XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools

2026-11-17 · cs.DC, cs.LG

XM-Sparse: sparse-attention serving over scale-up memory pools. Needs a multi-GPU scale-up fabric.

### 2611.30417 - ANOR: Scaling Sparse Attention with a GPU-PNM Computing Hierarchy

2026-11-23 · cs.AR

ANOR: sparse attention over a GPU-PNM computing hierarchy. Hardware architecture paper; no software path for us.

### 2611.13293 - Decode Token Parallelism: Memory-Efficient Distributed Attention Parallelism for Scalable LLM Decoding

2026-11-09 · cs.DC, cs.CL

Decode Token Parallelism across nodes - 64 GPUs, NVLink domains, weight placement decoupled from attention. Our deployment is deliberately single-card; relevant only if the 4 x 192K design ever moves to a fleet.

### 2611.04032 - ROCm InferaSim: Cut LLM Serving Trial Costs and Deploy the Best Configuration

2026-11-02 · cs.AI, cs.DC

ROCm InferaSim: predicts serving performance from at most one measured anchor per kernel set, 8.1% median error on time per output token, on MI355X with vLLM/SGLang/ATOM. Methodologically attractive (it is an anchor-and-laws scheme), but it needs those engines and multi-GPU configs; our config space is one deployment document on one card, where a real soak is cheaper than a simulator.

### 2611.07198 - Capability Gain from ISA to Shared Execution on AMD MI300A and MI250X

2026-11-04 · cs.DC

ISA-to-shared-execution capability study on MI300A/MI250X: peak instruction rates are not what applications achieve. Calibration material for roofline claims, not a lever.

### 2610.07443 - A Shape-Adaptive Architecture with Disaggregated Quantization for Efficient LLM Serving

2026-10-05 · cs.AR

DynaCore: a proposed accelerator (systolic array reshaping, Split-K on-array, disaggregated quantisation per phase). Hardware; the Split-K idea is one we already have as split-count sweeps.

### 2610.23796 - FuTransformer: FP8 prefill and INT4 decode for Llama-style inference on Hopper

2026-10-16 · cs.AI

FuTransformer: FP8 prefill + INT4 decode on Hopper. Hopper-specific pipelines (wgmma), and INT4 decode has no native matrix path on gfx12. The phase-split premise (prefill reuses weights, decode is weight/KV-read bound) is what we already exploit.

## What this window actually changes

1. **2611.29092 is the first published work on our exact model and KV geometry**, and it lands on the
   far-prefix / exact-window split we already have in the program (global planes + 1,024 window +
   sink + online merge). Its quality numbers at 3.06 and 2.06 bits are the missing evidence for
   whether sub-8-bit global planes are a real option for Inkling at all.
2. **Its premise contradicts the artifact we serve on position encoding** - verified 2026-11-29, see the
   entry above: the config says `rope_type neox, rope_theta 10000` and `nope_layers` lists all 48
   layers, while the published and deployed programs both launch `g_dsp_qk_rope` and the kernel
   rotates Q and K unconditionally. A rotation-based key code therefore has to commute with a rotary
   phase before it can be considered, and the paper's benign-offset argument does not transfer.
3. **Our depth problem is bandwidth, not format.** Every compression paper in this window that
   measures decode honestly either needs a fused read kernel (2610.33076 shows the collapse when you
   skip it) or reports a lossless ceiling near 1.1x on fp8 (2610.38210, 2611.32954). The two routes
   with a 3x-class multiplier are sub-8-bit on the far prefix (2611.29092) and skipping chunks
   entirely (2611.03200, 2610.09827).
4. **One closed decision is worth reopening on measurement.** 2610.38981 says our MTP ceiling of
   0.93x was derived from an assumption (expert-union growth) that does not hold for fine-grained MoE
   models. It is one paired measurement at 192K to find out.

## Open actions, cheapest first

| # | action | cost | decides |
|---|---|---|---|
| 1 | Settle the NoPE question with one fixed prompt at position ~5000, our logits vs llama.cpp with rope on/off | an hour | whether `nope_layers` is ignored by the generator (a port bug) and whether a rotation-based key code is legal at all |
| 2 | Capture plane correlation, residual dynamic range and per-dimension key energy on a few thousand tokens | hours | whether looped-plane redundancy (ResidualQuant, and now SRFT) is exploitable, or refuted, for `113c95b7` |
| 3 | Paired MTP verify-cost measurement at 192K, depths 2 and 4 | hours | reopen or finally close speculative decoding (2610.38981) |
| 4 | Add "issue budget per byte" and "kernels per token" to the kernel-result template | minutes | comparability with 2611.30027 / 2611.05150 style results |
| 5 | Value-based prefix retention over the existing 8 slots (PARK's index) | days | whether cap8 can be beaten by policy rather than capacity |
| 6 | Chunk-indexed selection prototype on the global planes (CISA shape) | week+ | the alternative to sub-8-bit: read fewer bytes rather than smaller bytes |
