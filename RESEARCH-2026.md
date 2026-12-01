# 2026 literature review — what changes our position, and what does not

Scope: fp8 / low-bit KV cache papers from 2026-01 to 2026-11, found by querying arxiv for
fp8+e4m3, KV cache, long context, microscaling/block scaling, rotation, looped transformers, and
AMD fp8 (111 unique hits). **Depth of reading: abstracts and metadata only.** Anything marked
"action" needs its methods read in full before implementation.

Our constraint set, which decides what is usable: one R9700 (31.86 GiB), gfx1201, Loom with a
source-defined program we patch ourselves, e4m3 unscaled KV at 16 KiB/token, 8 global KV
applications per token, 4 x 192K rows, decode 85.3 tok/s single-stream, and no logits channel in
the served API.

## Tier 1 — findings that change what we should do

### 1. Errors accumulate in decode, and our measurement does not see it
**KVarN: Variance-Normalized KV-Cache Quantization Mitigates Error Accumulation in Reasoning Tasks**
(2606.03458, 2026-06-02). States that KV quantization is normally evaluated "under prefill-like
settings" and that "errors behave differently under autoregressive decoding" — where "quantization
errors accumulate across timesteps, driven primarily by incorrect token scales". Their fix is
calibration-free: a Hadamard rotation plus dual-axis variance normalization on K and V.

**Why this matters to us: our whole KL number is a prefill-like measurement.** `tools/kl-depth2.py`
appends text and reads the captured logits at each position — teacher-forced, one pass, no error
fed back into the cache from a previously wrong token. Every position we measured (0.00304 on hard
text, top-1 99.72%) is therefore the *optimistic* regime, which is exactly the one the paper says
understates accumulation. This is the same concern the operator raised about long reasoning runs
("it won't be in the same language"), and it is not answered by our current evidence.

**Action (highest value, no new hardware):** measure decode-regime drift. Generate a long output
from each arm (fp8 and f16) at matched depth and compute cross-perplexity — score fp8-written text
under the f16 arm and vice versa — plus divergence between the two continuations over many tokens.
If cross-perplexity stays near self-perplexity, the caches are interchangeable in kind; if it
widens with generated length, our KL numbers were measuring the wrong thing.

### 2. Looped transformers have redundant KV across loops — we are not exploiting it
**ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals** (2610.10381,
2026-10-07). Observes that "KV states across loops are highly similar", keeps the final-loop KV as
a reference, and represents the other loops as low-precision residuals, with least-squares scaling,
rotation, and loop-wise mixed precision.

**Recency Is the Wrong Axis** (2610.34436, 2026-10-25) is the negative control for the same idea:
keeping only the deepest plane and sharing it elsewhere shrinks the cache up to R-fold, and the cost
is governed by how far the late loops' planes have *converged* (ripeness), not by recency. On one
model the deep planes were already within the bf16 rounding floor, so sharing cost nothing.

**Why this matters to us:** Inkling-2-Mini is a looped transformer — 24 physical layers expanded to
48 logical by looping the middle 12 three times — and our pool stores 8 separate KV planes per
token. If those planes are correlated the way the papers report for other looped models, then a
reference-plane-plus-residual layout buys precision at the same bytes, or bytes at the same
precision. At 8 planes, a 2-byte reference plane plus 7 one-byte residuals is 9 bytes instead of 8
(+12.5%) but each residual is a difference of two similar vectors, which e4m3 represents far more
accurately than either vector alone. Alternatively, keep 8 bytes and spend the residual bits where
the correlation is weakest.

**Action:** capture the KV planes for a few thousand tokens (a debug dump in the store kernels)
and measure pairwise plane correlation and residual dynamic range. That is a small, bounded
experiment and it decides whether this is worth a kernel change.

## Tier 2 — constraints on what our quality numbers can claim

### 3. Perplexity-class metrics can hide alignment damage
**Alignment Collapse Under KV Cache Quantization** (2606.09864, 2026-06-01) reports that 11
instruction-tuned models lose safety alignment under low-bit KV quantization, with Mistral-7B losing
15.2% of refusals at only 1.03x perplexity, and that the cause is geometric — safety features live
in a low-dimensional subspace 100-1000x more sensitive to quantization noise than the space
perplexity averages over.

We do not serve a safety-critical endpoint, but the methodological point stands: KL 0.00304 and
top-1 99.72% do not certify behavioural equivalence. Our own earlier finding — 0/8 identical
free-form outputs at 50.3% similarity against 8/8 identical for an f16 control — is the kind of
signal this paper says to take seriously rather than dismiss as sampling noise.

### 4. Loop-entry adapters are the fragile part of looped models, for weights
**Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness** (2609.30820,
2026-09-25): on Huginn-3.5B, per-channel INT4 fails primarily at the non-residual loop-entry
adapter, while quantizing the residual core is much less damaging ("feedback exposure"). Applies to
*weight* quantization, not our KV cache, but it is the reference if we ever shrink Inkling's
weights rather than its cache.

### 5. FP8 matmul is not where fp8 attention wins on AMD
**ZYFA: Speed and Accuracy of FP8 FlashAttention on AMD CDNA4** (2611.07496, 2026-11-05): on
MI355X, AITER kernels reach 39% of peak FP8 matrix throughput at 32K tokens versus 49% in BF16,
because softmax runs on vector units that FP8 does not accelerate; and unlike Hopper/Blackwell the
MI355X has no hardware tracking of matrix completion, so softmax/matmul overlap depends on
instruction order.

**This retroactively validates our design choice.** Our fp8 KV dequantizes to f16 on load and keeps
f16 WMMA rather than running fp8 matmuls. Given that the fp8 matrix path is not a clean 2x on AMD
and that attention is the numerically sensitive part, converting on load is the right trade.

### 6. Quantization can be net-faster when bandwidth-bound
**When Quantization Is Free: An int4 KV Cache That Outruns fp16 on Apple Silicon** (2605.05699,
2026-05-07): a fused kernel's dequant overhead is below the bandwidth savings, so int4 KV runs
*faster* than fp16. Consistent with our own measurement — fp8 single-stream decode 85.3 tok/s
versus the f16 baseline's 81.4 — quantization is not costing us decode throughput.

### 7. Asymmetric K/V precision is a live design space
**MpFA: QK4V8 FlashAttention** (2609.33135, 2026-09-27) runs NVFP4 for QK and FP8 for PV on
Blackwell; **UltraQuant** (2606.20474, 2026-06-18) does 4-bit KV for context-heavy agents with
asymmetric K/V treatment, Walsh-Hadamard rotation and block scales, using vLLM's FP8 KV as its
deployment anchor. Our planes are symmetric e4m3; if V tolerates fewer bits than K (which our own
write path hints at — V is already RMS-normalized per head, K is only norm-clipped), an asymmetric
layout would free capacity for either a fifth row or a wider K.

### 8. Correctness-first engineering on AMD fp8
**DeepSeek-V4-Flash on AMD gfx90a** (2609.15627, 2026-09-14): an initially fast execution path was
numerically wrong from a routed-expert W2 layout mismatch; the fix was repairing the layout at load
time and establishing fixed-token and hash-based correctness checks *before* further optimization.
Same lesson as our negative-control gate: a compiler that accepts a kernel proves nothing about
whether the kernel computes the right thing.

## Read but not actionable for us

- **SnapMLA** (2602.10718), **NVFP4-MLA** (2611.18972), **AscMLA** (2611.26106), **BitDecoding-FP4**
  (2611.09825): MLA / FP4 KV work. Inkling is not MLA, and gfx1201 has no FP4 matrix path.
- **MiSTiQ** (2611.21216), **FlagRot** (2611.03992), **IsoQuant** (2603.28430), **PolarQuant**
  (2603.29078), **OSCAR/OScaR** (2605.17757, 2605.19660), **HARP** (2605.29843), **FibQuant**
  (2605.11478): rotation and vector-quantization schemes aimed at 1-4 bit integer caches. Their
  gains come from fixing outlier structure that an int quantizer cannot represent; e4m3's floating
  exponent already absorbs scale, which is why our per-channel/per-row simulation returned 1.0x.
- **LoopKV** (2611.04137), **LoopVQ** (2611.05304), **LoopQuant** (2610.16368), **Loopy**
  (2610.05265), **BeNice!** (2610.31633), **LoopCache** (2611.24301): same looped-redundancy
  family as ResidualQuant; useful corroboration, none more directly implementable.
- **TriAttention** (2611.07256): per-tile mixed precision (skip/4-bit/8-bit) for long context.
  Requires a fused kernel with precision-grouped traversal — a rewrite, not a parameter change.

## The honest position

On a 1-byte cache we are at the format's precision ceiling: e4m3's 3-bit mantissa is the limit,
per-channel scaling buys nothing, and our measured cost on hard text (KL 0.00304) is slightly
better than llama.cpp running the same format on the same text (0.00387). The remaining headroom is
not in the format. It is in (a) measuring the decode regime we have not measured, and (b) exploiting
loop redundancy that the architecture gives us for free.
