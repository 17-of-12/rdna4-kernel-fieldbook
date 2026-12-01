# Cross-check: the V100 (sm_70) Inkling-2-Mini port — external numbers to grade our own against

Verified 2026-11-29 by reading the source, not the post. Scope: what an independent engine measures on the
same model, where we are ahead, where we are behind, and the two experiments their evidence changes.
Every external figure below is quoted from that repo's README unless marked **derived**; every figure
about us is from this tree's own records (sources named inline).

## The source

- `https://github.com/drcain1/ninfer-volta`, default branch `perf/v100-dflash2-swift`, 7 stars, created
  2026-08-28, last push 2026-11-29T19:03Z. README 25,373 B, 228 lines — the numbers below are in it, and
  it carries far more engineering detail than the Reddit post that surfaced it.
- Upstream `https://github.com/Neroued/ninfer` (3,459 stars, active) targets `sm_100`/`sm_120`.
- The Reddit prose was flagged "appears AI generated" by the subreddit's Stylome detector. The repository
  is the artifact worth grading; the post is a summary of it.

## What they run (their README, `examples/configs/v100-inkling2-mini.toml`)

| item | theirs | ours |
|---|---|---|
| device | Tesla V100 PCIe 32 GB, `sm_70`, stock 877.5 MHz HBM2 (~900 GB/s) | R9700, gfx1201 (~580-640 GB/s per `SKILL.md`) |
| weights | `NVFP4_MUL` layers 0-19 + `MXFP8` layers 20-23, 18.89 GiB artifact, no repacking | package weights ~16.4 GiB (`SKILL.md` §KV arithmetic) |
| global KV | fp8 | fp8 e4m3, unscaled |
| sliding-window KV | **bf16** | **fp8** |
| KV per token | ~21.8 KB (10.61 GiB pool / 511,500 tokens; they quote ~20 KB) | 16.4 KB (16,384 B global + SWA ring amortised) |
| pool / lanes | 511,500 tokens, 4 lanes, `max_context` 327,680, 0 B host cache, peak 31,842 MiB | 1,835,008 tokens, 4 rows x 196,608, elastic 28 GiB |
| low-precision compute | no fp8/bf16/fp4 tensor cores on Volta — software-emulated onto fp16 `mma.sync.m8n8k4`, kernels audited `STACK:0 LOCAL:0` with cuobjdump | dequant on load, f16 WMMA (same design choice; see `RESEARCH-2026.md` §5) |
| speculator | DSpark K=7 + Markov RNN, adaptive, CUDA graphs | shipped, not enabled (`draft_depth=0`) |
| vision | 23-layer PE-Lang ViT, in the same package | not served |

Note they spend *more* bytes on SWA KV than we do and still decode faster at depth — bytes are not the limiter.

## Measured, theirs vs ours

Their serving table (greedy, `temperature=0`, 4 lanes, CUDA graphs, adaptive DSpark K=7 on, stock clocks):

| workload | theirs | ours | note |
|---|---:|---:|---|
| short prose decode | 73.36 tok/s | **85.3 tok/s** (126-token streams, greedy, `SKILL.md`) | like-for-like; we are ahead |
| 1.6K cold decode | 106.29 tok/s (35.8 ms/rnd: 32.2 target + 3.2 draft) | 53.9 tok/s at 54K depth | theirs includes speculative acceptance |
| copy-edit decode (the 151 tok/s headline) | 151.03 tok/s (32.9 ms/rnd, ~4 accepted of 8) | — | spec-decode win on a high-acceptance task, not a general decode rate |
| prefill 9.1K | 2,689.9 tok/s | **3,834 tok/s at 24K, 3,343 at 54K** (`REPRODUCE.md`) | we are ahead |
| prefill 33.3K | 2,439.4 tok/s | — | |
| decode at 155K-193K | **78.8 tok/s** | **32.8 tok/s at 195,424** (`STATUS.md` ladder, 30.5 ms/step) | the gap that matters: 2.4x |
| decode 232K / 310K | 69.1-80.6 / 45.6-65.1 tok/s | — | we have no rung above 195K on the ladder |
| marginal deep prefill | 966 tok/s (193K), 680 (310K) | — | 0 -> 310K in 4m55s |

Derived (arithmetic on the rows above, not their claim): at 193K their whole 8-token verification round
costs about what our single-token step costs (30.5 ms at 195K), i.e. ~6-7 ms per token-slot against our
30.5 ms. We give up 1.4x of bandwidth and use 0.75x their KV bytes, so the 2.4x end-to-end gap cannot be
bandwidth. It matches the roofline estimate already recorded for `RESEARCH-2026-11-TRIAGE.md` (KV streaming
is ~5 ms of the 30.5 ms at 195K): **our deep decode is limited by per-layer kernel and dispatch efficiency,
not by KV bytes and not by the format.**

## Speculative decoding: their evidence, and whose window owns it

Their accepted/round is 4.06 of 8 at 33K (~40.7 ms/rnd, 99.73 tok/s) — about 46% per drafted position,
which is consistent with our own measured acceptance (0.53 at depth 1, 0.83 at depth 2, `TODO.md`). Our
drafter was never the problem; our *modelled* verify cost was. They pay a verify pass that is cheap
because it is one KV pass serving 8 queries behind CUDA graphs and fused kernels.

This is the third independent line of evidence that the 0.93x MTP ceiling was a modelling error —
alongside arXiv 2610.38981 (verify cost set by routing overlap and L2, not expert-union bytes) and the
2611.29092 authors' observation that looped-model serving overhead is kernels-per-token.

**Do not re-open this here: the tree already has it.** `tools/c2/drafting-on-20261129/` (pre-registered
config-only decision window, commits `0845c6b`, `5882f63`) and `tools/c2/drafter-fp8-20261129/`
(pre-registration STOPped at step 1 by `76e4224`: the drafter pool store is not target-conditioned, so the
pool-safety gate is unsatisfiable without a prep change). This note contributes the external benchmark and
the per-round arithmetic to that window, nothing more.

## The position-encoding anomaly now has a second witness

- arXiv 2611.29092 (2026-11-21) states Inkling-2-Mini is "hybrid NoPE": no rotary embeddings, position via
  depthwise short convolutions plus a 1,024-token banded relative bias, tail identically zero.
- This port's README describes the same model's attention as **"relative-position SWA + FP8 global
  attention"** and never mentions RoPE anywhere in 228 lines, while spending `bias_s` SMEM and a
  "Relative Attention" kernel on the bias.
- Our package disagrees three ways: `llm_config.json` has `rope_type = neox`, `rope_theta = 10000.0`
  **and** `nope_layers` listing all 48 logical layers; and both the published program
  (`[deploy-root]/Inkling-2-Mini/program/llm.loom`) and ours launch `g_dsp_qk_rope` at 3 sites, with the body
  rotating Q and K unconditionally (`tmp/reproduce/live/llm.loom` line 41152: `exp(ln theta * p)`, `pos *
  freq`, `sinf`/`cosf`, guarded only by `if live` and `if is_q`).
- What the drafter STOP (`76e4224`) adds: the *target* pool stores **RoPE'd, rms-normalised K** — so the
  rope launch is not dead code, its output reaches the KV pool. That settles "is the rotation executed"
  (yes). It does not settle "does the checkpoint want it".

Two mutually exclusive worlds remain: (a) the model is structurally NoPE, both other engines are right,
and Loom's generator emits a template rope kernel that `nope_layers` was supposed to suppress — in which
case our absolute quality is impaired and every self-relative number we have (KL fp8-vs-f16, top-1 within
our own arms) is blind to it; or (b) the checkpoint really is rope'd and two independent engines are
missing it. Cheap discriminator below.

## The discriminator we have never had: an absolute PPL cross-check

Every quality number in this tree is relative to our own f16 arm. Their published absolute perplexities
give us an external target on the same model family:

| corpus | scored tokens | their PPL |
|---|---:|---:|
| `wikipedia_en.txt` (8K/4K windows, `prefill-chunk 4096`) | 2,892 | **5.4466 fp8 KV**, 5.4509 bf16 KV (NLL 1.695786) |
| `ninfer-ppl-1m-v1 / quick` (4 domains) | 291,842 | **3.9146 fp8 KV** (NLL 1.364719) |

Recipe: same text, same tokenizer, our service, PPL = mean NLL over the scored positions. The logits
path already exists: `tools/kl-depth2.py` POSTs `{"model", "position", "token_ids"}` to the engine's
`/v1/sequences` endpoint and decodes the base64 float32 rows it streams back, so a PPL harness is a
scoring loop over that same capture (each row scored against its own next token), not new plumbing.
Weight-quant mismatch (`NVFP4`/`MXFP8` vs our package) means expect an offset, not equality.

How to read it:
- Within ~0.3 PPL at 2.9K tokens: the port is externally consistent, rope is at worst harmless, and the
  rope question stops being urgent.
- Worse by ~1.0 PPL or more: a port defect, and the rope launch is the first suspect — then the A/B is a
  text-exact patch dropping the three `g_dsp_qk_rope` launches, same fixture, same tokenizer.
- Their own bf16-vs-fp8 delta is 0.0043 PPL on 2,892 tokens: this corpus is too small to resolve format
  changes. It is a port-defect detector, not a quantisation gate.

## Kernel techniques of theirs worth reading before our next depth campaign

Each line is their measurement on V100, not ours; quoted because the shapes match ours.

- **Prefill attention: 128 rows/CTA beats 64 rows/CTA Q-in-registers** (384 vs 768 CTAs, 59.19 vs 82-99
  ms/layer at 64K) because halving CTA count halves L2 K/V read traffic. Their conclusion, worth testing
  against our span/split geometry: CTA count is a *traffic* parameter, not just an occupancy one.
- **Stage fp16 K/V once through `gather`, instead of paged-dequantising inside every CTA** (59.9 vs 62.2 ms
  at 64K; 181.6 vs 189.2 at 192K). Directly relevant to our fp8 store-to-decode path.
- **Tiled relative attention, 12 warps/SM on `96x64` tiles**, register-prefetched XOR-swizzled K/V,
  register-shuffled P (zero `p_s` SMEM), `bias_s` in 73 KB dynamic SMEM — 1.48x on both FP8 global and BF16
  SWA prefill. Their bias-and-tile layout is the closest published analogue to our `g_ink_attn_split*`
  family.
- **Empty-split fast-exit on idle decode splits** — cheap, and our split-256 decode has idle splits by
  construction at short context.
- Decode MoE fast paths at `T <= 128`: 100%-coalesced 128 B `__ldcs` `gate_up`, 64 B/row `down`, warp-
  interleaved `HMMA.884` above `count >= 3`; NVFP4 `down` -19%, MXFP8 `gate_up` -23%. Our MoE decode is
  the same shape (h=2304, i=1152, e=128, k=8) and we have measured `moe_pad`/`gu`/`dn` work already.

## What does not transfer

- Their whole stack is NVIDIA-specific (`mma.sync`, cuobjdump audits, CUDA graphs); none of the code is
  usable, only the shapes and conclusions.
- Their decode figures include adaptive DSpark acceptance, so tok/s is not comparable to our non-spec
  steps; the ms/rnd and target/draft splits are the comparable quantities.
- Both engines measure at different clock/thermal conditions; V100 stock-clocked HBM2 is a stable number,
  ours is not tracked per run.
- Vision (23-layer PE-Lang ViT) is a capability difference, not a performance one: we serve text only.

## Actions

| # | action | card time | decides |
|---|---|---|---|
| 1 | Absolute PPL cross-check on `wikipedia_en.txt` (2,892 scored tokens) against 5.4466 / 5.4509 | minutes, one short prefill, no deployment change | whether the port is externally consistent and whether the rope anomaly is a defect |
| 2 | Only if #1 is bad: rope-less variant via text-exact patch dropping the 3 launches, same fixture | minutes | the two worlds above |
| 3 | Feed the per-round arithmetic above into `tools/c2/drafting-on-20261129/` as external evidence (it is that window's decision, not this note's) | none | already owned there |
| 4 | Read their tiled relative-attention and CTA-count findings before the next depth campaign | none | where the 2.4x deep-decode gap actually lives |

## Friction

- Unclear direction: "update your findings into the project notes" does not say which file, and the tree's
  notes are spread across `RESEARCH-2026.md`, `RESEARCH-2026-11-TRIAGE.md`, `STATUS.md`, `RESULTS.md` and
  `TODO.md`. Chose a new standalone file and touched none of the shared ones, because two agents are mid-window.
- Surprising default: nothing in this tree records an *absolute* quality number for the served model, so the
  external cross-check had no internal counterpart to compare against; the PPL path had to be re-derived
  from `tools/kl-depth2.py` rather than read off an existing record.
- Missing tooling: no corpus-NLL command exists. `bin/quality.py` is a task-accuracy harness and
  `tools/kl-depth2.py` captures logits per position but only feeds the KL comparison, so action #1 needs a
  small scoring script over the existing `/v1/sequences` capture rather than a stored measurement.
