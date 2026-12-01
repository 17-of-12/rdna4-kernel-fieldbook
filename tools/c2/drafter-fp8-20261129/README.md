# drafter-fp8: fp8-KV drafter fork — pre-registered card window, STOPped at step 1 (CPU-only)

Window 2026-11-29. CPU-only: no card, no [gpu-host] invocation, no deployment. The pre-registered
stop rule (task step 1) fired during static analysis of the live program, **before any card
contact**. This file records the intended pre-registration, the stop, the evidence, and the
required prep change, so the next window starts from this record (normquant-card-20261128
convention: a STOPped window is recorded, not amended, and not reopened silently).

## Intended pre-registration (as dispatched — now void)

Arms (fp8 package, [gpu-host] `loom-serve-gfx12`, card3 only):

| arm | draft_depth | what |
|---|---:|---|
| A | 0 | fp8 + drafting off (current production state, `113c95b7…`) |
| B | 1 | fp8 + drafting depth 1 (requires the drafter-fp8 variant) |
| C | 2 | fp8 + drafting depth 2 (requires the drafter-fp8 variant) |

Gates:
1. **Pool safety (pre-registered, card-side):** the pooled KV bytes written by the drafter are
   byte-identical to what the non-draft path writes for the same tokens.
2. Acceptance rate, measured (not assumed).
3. KL of the drafted vs non-drafted distribution at matched positions (docs/23 L2 instrument).
4. Throughput, interleaved A/B same-session ratios only (trap 13/21: cross-day absolutes drift
   up to 5%; within-session repeatability ~2.5%).
5. Decision rule honouring the measured MTP economics (FP8-RESULTS.md §2 / docs/29): acceptance
   0.53 (depth 1) / 0.83 (depth 2), tokens-per-verify 1.53 / 1.83, **decode gain only +5% /
   +3.6%, depth 4 regresses, `continuation_epochs=2` crashes the server past 60K depth** — so
   depth 4 is excluded and a B/C arm only ships if it beats A by more than the 2.5% band over
   ≥16 adjacent pairs AND clears gates 1–3; expected gain is small, so the floor is a guard, not
   a claim.

Arms B/C are **unrunnable without the variant**: in the live program the drafter's pool write
(`g_dsp_kv_store_paged`) is f16 at 2048 B position stride (`@g_kv_offset`) into the fp8 pool
(1024 B stride) — one drafter write clobbers two fp8 slots.

## The stop (step 1: value semantics)

**The drafter's store does NOT apply the target store's conditioning. The fork would write
different values into the target's pool and silently change the target's attention. Per the
dispatched decision rule the transform is NOT shipped.** The pool-safety gate above is
unsatisfiable by construction: the drafter's pool bytes differ from the non-draft path's bytes
because they are *different values* (different projections, different conditioning), not the
same value at different quantization.

Evidence (live program `tmp/reproduce/live/llm.loom`, sha256
`113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`, 83,582 lines — verified
against the pin in lean-kernel AGENTS.md §2):

1. **Different source values.** `@llm_dflash_warm` (81622–81884; comment at 81622: "fuse 4
   target taps [5, 23, 41, 48] -> context KV … layer 1 into paged FP16 %arena") projects the
   drafter's OWN `blk.N.attn_k_ctx` / `blk.N.attn_v_ctx` weights (81671/81742/81812) over the
   fused taps (`g_dsp_fuse_norm` + q8 GEMM) and dispatches the result into
   `g_dsp_kv_store_paged` at 81809. The target's K/V for the same tokens come from its sconv
   path and are written by `g_ink_sconv1_dyn_kv_prep_store` (20745–20947; the only dispatched
   full-attention pool writer — `g_ink_kv_prep_store` (23348) has zero dispatch sites in the
   live program).
2. **Different conditioning, K.** Drafter store (40708–40836): K = RoPE(RMSnorm(K)·w) —
   per-head 128-dim mean-square `rsqrtf` (inv_d 0.0078125, eps 1e-6), × per-dim
   `attn_k_ctx_norm` weight (view<128xf32>), × positional RoPE (sinf/cosf, log-frequency base
   `exp(i·ln -0.21586735246819178)`). Target store: K = sconv output norm-CLIPPED,
   `min(1, 22.627/‖K‖₂)` (20848–20857) — no normalisation, no weight, no RoPE. RoPE exists
   nowhere in the target path: every `sinf`/`cosf` in the program is inside the `g_dsp_*`
   family; the target readers take a `%rel_bias` buffer (on-the-fly relative-position bias,
   e.g. `g_ink_attn_split` 23419+, bias view at 23509) instead.
3. **Different conditioning, V.** Drafter store: V = raw projection output, straight
   `fptrunc` to f16 (40824–40832). Target store: V = sconv output RMS-normalised
   (`rsqrtf(mean(V²)+1e-6)`, 20917–20926).
4. **Who reads the drafter's bytes.** The warm stage overwrites the last-committed token's
   pool slot (row/pos from `%metadata`) with drafter-domain K/V. The target's subsequent
   attention (all full-attention visits, fp8 reader, no-RoPE domain) then reads those slots —
   the target's own K/V for that token are gone from the pool. (The drafter's own reader,
   `g_dsp_attn_split_full` 41547–41768, is plain Q·K with scale 1/√128 and NO relative bias,
   consistent with its own RoPE'd Q/K domain via `g_dsp_qk_rope` 41152–41322 — i.e. the drafter
   attention is built around the drafter-domain pool keys.)
5. **Dequant mechanics DO match** (the only part of the fork that transfers): the reader's
   `view<8x32x4xf16>` → `vector.load` → `vector<4xf16>` → `vector.extf` → f32 pattern is the
   same shape the main decode readers use in fp8 (`view<8x32x4xf8E4M3>` → `vector<4xf8E4M3>` →
   `vector.extf` → f32, e.g. `g_ink_attn_split` pool loads 23537–23542). The fork would change only the
   encoding (e4m3), the stride (1024, `@g_kv_offset8`), and the value's fate in the target's
   reader — the values themselves stay drafter-domain.
6. **Scope of the pool-touched drafter family (verified, as scoped by the task):** of the 16
   `g_dsp_*` kernels exactly two reference `@g_kv_offset` + `%arena`: `g_dsp_kv_store_paged`
   (1 call, 2 arena views — writes) and `g_dsp_attn_split_full` (1 call, 2 arena views —
   reads). `g_dsp_kv_store_swa` / `g_dsp_attn_split_swa` use `%carry` (the drafter's private
   f16 SWA ring; dispatches 81739/81880 → `%carry`) and no `@g_kv_offset` — untouched. Draft
   region geometry (`%draft_pos_bytes 2048`, `%draft_block_bytes 32768`,
   `tmp/program/storage.loom` 114/198) is a separate storage region, untouched by any fork.

## Required prep change (reported per the stop rule)

For the pool-safety gate to be satisfiable, the warm path must store the TARGET's K/V for the
warm token — the same sconv K/V the deployed writer uses — with the target's conditioning
(K norm-clip 22.627; V RMS-normalise), via `@g_kv_offset8` / 1024 stride / e4m3 `fptrunc`.
Consequences that make this a model-level change, not a two-kernel byte transform:

- the drafter's blk.1 attention (`g_dsp_attn_split_full` + `g_dsp_qk_rope` domain) is built
  around its own RoPE'd ctx domain; target-domain pool keys invalidate it as trained →
  re-derivation/retraining, or
- the design intent is that the pool slot legitimately holds drafter-domain K/V (the
  distillation is trained to approximate the target's K/V), in which case gate 1 is the wrong
  gate and the correct safety gate is (a) a pool-slot audit — whole pool byte-identical between
  drafting off/on EXCEPT the warm-token slot — plus (b) the KL gate of gate 3; and the target's
  attention over the warm slot changes by exactly the distillation error, which is a
  model-quality decision for the architect, not a kernel decision.

Either branch needs an architect decision and (branch 1) training; neither is a byte
substitution. With the measured MTP economics (+5%/+3.6%, depth-4 regression, epochs=2 crash,
docs/29), the expected upside of enabling drafting at all is small — the prep decision should
weigh that before any window reopens.

## What was NOT done (and why)

- No transform (`tools/gen_fp8_drafter.py`) written, no variant program built, no
  `loom-compile` run: the dispatched stop rule ("stop and report the required prep change
  rather than shipping a transform") fired at step 1. The would-be substitution set (two
  kernels: `view<…xf16>`→`view<…xf8E4M3>`, loads gain `vector.extf` to the main readers' shape,
  `@g_kv_offset`→`@g_kv_offset8`, `%pos_bytes 2048→1024`; byte-identical asserts for the other
  14 `g_dsp_*` bodies, the SWA ring, and the draft-region geometry) is described here and in
  the dispatch report and can be reconstructed from `tools/gen_fp8.py`'s style if the prep
  change lands.
- No card window opened, no deployment, no `[deploy-root]` contact, no [gpu-host] invocation of any
  kind (CPU-only task; the stop made card work moot).
- No changes to the deployed program, the production package, or any `g_dsp_*` / SWA /
  drafter-region bytes.

## CORRECTION (2026-11-29, same day): the stop was wrong, and so was its reasoning

The stop above concluded that the warm stage overwrites the **target's** pool slot with drafter-domain K/V. It does not.
The conclusion came from reading a kernel's stride without checking **which buffer the command is bound to**, and the
buffer bindings say the two regions are disjoint:

| evidence | source |
|---|---|
| warm/propose receive `%draft_origins` and `%draft_cache` | deployed `control.loom:4280`, `:4307` |
| advance/verify receive `%origins` and `%state` | deployed `control.loom:2752`, `:4285`, `:4293` |
| `storage.loom` declares a **second cache region** — allocation 9, 2 planes, 2048 B/position, `block_bytes 32768`, with its own copy of the page table, returned as the 4th value | deployed `storage.loom:113-116`, `:193-209`, `:215` |
| target writers address `%state` at 1024 B/position, `fslot*2`, e4m3 | live `llm.loom:20783-20857`, `:21999-22004` |
| the drafter's pool reads come from its own region and its own table | live `llm.loom:41611-41617`, `:41649-41654` |

Consequences, in order of importance:

1. **Enabling speculative decoding on the fp8 package requires no kernel change at all.** The drafter's cache is its own
   f16 region; the target's pool being e4m3 is irrelevant to it. The "two-kernel fork" framing in the pre-registration
   was inherited from the stop and is also wrong.
2. **The required-prep-change analysis above is withdrawn.** There is no domain collision to fix, and the "pool-safety
   byte-identity gate" was testing the wrong thing: the two regions cannot alias.
3. **The step-1 value-semantics finding still stands and is still useful**: the drafter writes RoPE'd, RMS-normalised K
   and raw V in *its* domain, which is exactly what its own trained attention expects. What was wrong was the
   implication that this touches the target.
4. **A quality gap remains, unrelated to this stop**: drafting was measured for throughput and acceptance only
   (acceptance 0.53/0.83, +5% depth 1, +3.6% depth 2, regression at depth 4, `FP8-RESULTS.md:633-646`), never for KL —
   `FP8-RESULTS.md:12` records that the KL gate could not run for the draft path. That is the gate the drafting-on
   window still owes.

Also worth recording: a follow-up survey claimed the deployed `storage.loom:52` declares `plane_count 16 x 2048 B` and
the arena is therefore over-allocated ~2x. **That is false** — the deployed file reads `%kv_position_bytes 1024` at
`:51` and `%plane_count 16` at `:52`, and the target region's `%block_bytes` is `16384` (`:191`), giving 16,384 B per
position. The claim came from a stale `reference/inkling-package/storage.loom`, which is not the deployed file.

## Pins

| artifact | identity |
|---|---|
| live program (input, read-only) | `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`, 5,849,037 B, 83,582 lines, `tmp/reproduce/live/llm.loom` |
| kernel line anchors | `@g_kv_offset` 10, `@g_kv_offset8` 37; `g_ink_sconv1_dyn_kv_prep_store` 20745; `g_ink_kv_prep_store` 23348; `g_ink_attn_split` 23419 (%rel_bias param, bias view 23509, pool loads 23537–23542); `g_dsp_kv_store_paged` 40708 (2048 stride 40740, K norm 40770, K rope 40790/40803, K f16 store 40811–40819, V raw f16 store 40824–40832); `g_dsp_kv_store_swa` 40837; `g_dsp_qk_rope` 41152; `g_dsp_attn_split_swa` 41323; `g_dsp_attn_split_full` 41547; `@llm_advance` 50837; `@llm_verify` 66599; `@llm_dflash_warm` 81624 (comment 81622, pool store dispatch 81809, ring stores 81739/81880); `@llm_dflash_propose` 81885 (`g_dsp_qk_rope` 82310, `g_dsp_attn_split_full` 82311, `g_dsp_step_commit` 82664) |
| measured MTP reference | `kernel-autotune/FP8-RESULTS.md` §2; `docs/29-LOOPED-MODEL-RESEARCH.md` (acceptance 0.53/0.83, +5%/+3.6%, depth-4 regression, epochs=2 crash past 60K) |
| draft_depth-0 history | `tools/c2/headp40-deploy-20261128/README.md` (draft path never run in production; service has never compiled it) |
