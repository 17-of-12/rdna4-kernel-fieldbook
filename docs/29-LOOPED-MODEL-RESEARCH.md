# 29 — Looped-model research assessment: Floodgates, PackLoop, MoLT (2026-11-27)

## Architectural verdict: Inkling-2-Mini IS looped — but depth 3, and speculation's core premise is refuted by our own measurements

**Ours, from the tree:** 24 physical layers; middle 12 (blk.12–23) run 3× per token → **48 layer visits/token**
(`kernel-autotune/MODEL-GEOMETRY.md:14`, `h.md:11`). The deployed-family program encodes it directly:
`tmp/reproduce/comb_l1/llm.comb_l1.loom` has 96 `kernel.launch @g_ink_moe_topk` sites = 48 visits × 2 gated paths
(decode/prefill); **visits 12/24/36 all bind the same weight parameter `"blk.12.exp_probs_b.bias"`** (lines
54318/58371/63057) — weight reuse across loop iterations is literal in the IR. Only 24 distinct `blk.N` weight sets
exist; Paiton's sequencer agrees (PAITON-STEP-ABI.md). The task's "44-visit" count appears nowhere — it is 48 (Friction).

**Shallow/deep distinction exists**, caveat: one loop iteration = 24 visits, full depth = 48. Our shallow pass costs
~50% of a step versus ~25% for Floodgates' R=4 Ouro models (their §3), because our 12 non-looped layers always run.
Elastic drafting (their lever on R=32 models) does not apply at R=3.

**The decisive measurement is already in our ledger.** loom-serve supports speculative decoding today: the model's own
MTP head (`block_size 8`; MODEL-GEOMETRY.md:25) with `draft_depth` 0..15 and 16 compiled `g_dsp_*` drafter kernels;
production runs `draft_depth=0`. Measured at four rows (FP8-RESULTS.md §2): acceptance 0.53 (depth 1) / 0.83 (depth 2),
tokens-per-verify 1.53 / 1.83 — **decode gain only +5% / +3.6%; depth 4 regresses**; `continuation_epochs=2` crashes the
server past 60K depth. Their stated root cause: "verifying N tokens costs close to N single-token passes in this engine:
the MoE expert union grows with every verified token." Speculation's "verification ≈ free" premise — Floodgates assumes
it at batch 1 (their §3) — is false on a routed MoE on this engine. The mechanism fits the architecture; the measured
engine economics do not.

## Floodgates (arXiv:2611.33896) — drafter quality is not our bottleneck; verification is

Theirs: up to 7.5× (Abstract, R=32 models, 24 elastic passes); on 4-loop Ouro 1.4B, 5.5× on GSM8K/MATH-500 with 7.0–7.6
accepted tokens/step from a 61M-param LoRA at 25% draft depth (their Table 3); lossless via adapters active only while
drafting (§3).

Applicability: implementable in principle — our program is generator-produced (`gen_llm.py`); the draft path is a third
gated branch per visit plus adapter weights in the weights buffer. What it needs: (1) trained LoRA + mask vector — but
training a 26B model needs bf16 master weights (52 GB > the R9700's 32 GB), and our training lane is **blocked**
("Strix Halo kernel KFD bug", `fine-tuning/SKILL.md`); (2) engine support: `draft_depth` is MTP-specific (SDK 0.3.0); a
Floodgates epoch needs SDK cooperation or a generator hack. Ceiling math with our numbers: speedup ≈ τ·T₁/(0.5·T₁ +
τ·T₁) = τ/(τ+0.5) when verify costs ~τ single passes (measured) — at their best τ≈7 that is **0.93×, a slowdown**. It
pays only if verification amortization (expert-union bucketing; EVICT, RESEARCH #34) is fixed first.

First experiment (only if a training lane materializes): train ~60–100M LoRA params on self-generated continuations
(eq. 5), add the draft path to a scratch program, then a pre-registered paired A/B at the production-shaped load (4 rows,
60K depth; FP8-RESULTS protocol). Kill criterion: decode tok/s must beat the `draft_depth=0` baseline 36.6 tok/s by more
than the 2.5% within-session repeatability band over ≥16 adjacent pairs (lean-kernel AGENTS.md §5:21) **and** beat the
MTP's +5%; else kill. Cost: engine/generator work ≈ days–weeks; training ≈ days on a Strix Halo iGPU (lane unverified);
card window ≈ 1–2 h on [gpu-host]. Expected: killed by the verify-cost term, not by acceptance.

## PackLoop (arXiv:2611.30205) — right diagnosis, wrong prerequisites for us

Theirs: 1.25× median / 1.76× max over per-point-best schedules across 164 load points (Abstract, §5.2); exact FP32
equivalence; lead widens with concurrency and context (1.49× at 64 reqs/1K ctx; 1.05→1.76× at 8K, 1.34× at 32K, §5.2).
Setup: Ouro 1.4–2.6B, T=4, BF16, RTX 3090/H100/4090, contexts ≤32K (their §5.1) — ours is 196K, 6× their maximum, fp8
KV, four sessions.

It needs scheduler-level row packing inside loom-serve (SDK-owned; we only edit the program) and per-loop KV rows — our
KV is per-visit planes (48 visits, 8 global). And their premise "positions inside a row are nearly free" (8 pos = 1.37×,
their §3) fails on our current kernel: span 16 costs 8× span 1 (0.844 vs 0.106 ms at 8K, h.md table), and comb_l1 `_l1`
is span-1-only. First experiment: a program-only span sweep (2/4/8) at 196K on [gpu-host]. Kill criterion: if marginal
position cost ≥1.2× linear at span 2–4, their cost model is refuted on our hardware and the tiled-reader rewrite (h.md
Option A) becomes a prerequisite — weeks before PackLoop itself is reachable. Honest cost: SDK scheduler change we
cannot make alone + kernel rewrite; no card measurement justified yet.

## MoLT (arXiv:2611.34923) — research direction, not a serving lever

Their adaptation is 100B-token continued pretraining (Abstract; Qwen3.5-0.8B, 1.4× mean token efficiency). For a
26B-class model on one card that is a non-starter: ~100B × 3.4B active × 6 ≈ 2×10²¹ FLOPs ≈ **1.5–2 years at a
sustained 40 TFLOPS on one Strix Halo iGPU**; bf16 masters (52 GB) won't fit the R9700; our training lane is currently
blocked (KFD bug). It also changes the architecture and the output distribution (not lossless) — every L1/L2/L3
equivalence gate (docs/23) re-runs against a new port. Worth tracking for a future multi-GPU program; not actionable for
Inkling-2-Mini serving.

## Friction

Unclear directions:   "the 44-visit layer count" — no 44 exists; program and all docs say 48 visits; I used 48 and flagged the premise.
Unclear directions:   "we have a nightly Strix Halo training lane" — no such lane found; fine-tuning is blocked on the Strix Halo KFD bug; I costed the experiments as lane-unverified.
Surprising defaults:  loom kernels launch via `kernel.launch`, not `call @` — counting call sites gave zero until the dialect was identified.
