# FP8 External Notes — Inkling-2-Mini fp8 KV research

Research date: 2026-11-22. Scope: five questions on Loom/HRX, llama.cpp, and Radiance
fp8 KV support, plus published fp8-KV numerical practice. Every claim carries a URL;
inferences are marked INFERENCE; things that could not be confirmed are marked UNVERIFIED.
Local anchors referenced: `FP8-KV-PLAN.md`, `MODEL-GEOMETRY.md`,
`work/kernels/g_ink_attention_flash2_ts2.loom`.

---

## Q1. What does upstream Loom/HRX have for fp8 or quantized KV?

**Short answer: compiler-level FP8 support exists; no KV-cache fp8/quant feature exists
anywhere in the public Loom surface. The shipped Inkling-2-Mini Loom package stores KV in
f16; no fp8-KV Inkling package or issue exists upstream.**

### Loom compiler FP8 (real, and gfx1201-specific)

Repo: `ROCm/hrx-system`, Loom tree under `loom/`.
(https://github.com/ROCm/hrx-system)

- FP8 encoding/decoding was added to the compiler 2026-09→11 as a sequence of PRs, e.g.:
  - `feat(loom): add FP8 encoding and decoding support` — 2026-09-22
    https://github.com/ROCm/hrx-system/pull/842
  - `feat(loom): support fp8 conversion and WMMA ops` — 2026-10-05
    https://github.com/ROCm/hrx-system/pull/1243
  - `feat(loom): Add fp8 encoding` — 2026-10-14
    https://github.com/ROCm/hrx-system/pull/1725
  - `feat(loom): add native FP8 support for RDNA4` — 2026-11-05
    https://github.com/ROCm/hrx-system/pull/2657
  - `fix(loom): handle fp8 in constant folding pass` — 2026-11-14
    https://github.com/ROCm/hrx-system/pull/3278
- Native-FP8 hardware tests exist for the RDNA4 family, including a gfx1201 encode test
  (`loom/src/loom/target/arch/amdgpu/test/source_low/fp8_encode_gfx1201.loom-test`) and
  `rdna4m_native_fp8.loom-test`, `mma_native_fp8.loom-test` (repo tree, same URL).
  (Same compiler facts as local `FP8-KV-PLAN.md` §D1: `f8E4M3` type,
  `V_CVT_F32_FP8` / `V_CVT_PK_F32_FP8` / `V_WMMA ... FP8` on `amdgpu.rdna4m.core`.)
- Recent gfx12 bug fixed upstream (context for SDK choice):
  `[Loom][AMDGPU][gfx12] WMMA f32 accumulator layout mismatch for wave64 layouts` —
  https://github.com/ROCm/hrx-system/issues/3487 , opened 2026-11-20, **closed**;
  body: "The bug reproduces in the Loom compiler version shipped in hrx-loom 0.2.0 and is
  fixed in hrx-loom 0.3.0."

### Loom serving docs: no fp8 KV option

- `loom/docs/src/serving/model-documents.md` — "Source preparation declares the page size
  and storage layout; the compiler derives the per-evaluation page count."
  https://github.com/ROCm/hrx-system/blob/main/loom/docs/src/serving/model-documents.md
  No KV dtype selection, no fp8 mention. (Same doc set as
  `serving/inkling-model-documents.md`, which defines the paged pool geometry but no
  dtype knobs.)
- The compiler test corpus's KV kernels are f32 only: `paged_kv_block_gather_score_tile_f32.loom`,
  `split_kv_online_softmax_combine_f32.loom`, `paged_kv_block_gather_softmax_f32.loom`
  (repo tree under `loom/src/loom/kernels/attention/`).
- A GitHub issue search for "fp8 kv" in `ROCm/hrx-system` returns no KV-cache fp8 feature
  request or PR: https://github.com/search?q=repo%3AROCm%2Fhrx-system+fp8+kv&type=issues
  (checked 2026-11-22; the fp8 hits are the compiler PRs above.)

### The "loom-fun" / "loom-lang" surface (public packages + skills)

- GitHub org `loom-fun`: `loom-skills` (skills, updated 2026-11-19), `weaver`, `loom-dev`
  (updated 2026-11-12), `gufo`, `loom-gufo-extension`. https://github.com/loom-fun
- `loom-skills` KV knowledge facet `kv-le2` documents **shapes, not dtypes**:
  "KV cache layouts, page geometry, and attention-kernel operand shapes" —
  https://github.com/loom-fun/loom-skills/blob/main/skills/loom-kb/facet/kv-le2/README.md
- `loom-skills` quantization knowledge (all **weight** formats, no KV fp8):
  https://github.com/loom-fun/loom-skills/tree/main/skills/loom-kb/quant
  — `bf16, f16, f32, iq3_s, iq4_nl, iq4_xs, mxfp4, mxfp4s, q3_k, q4_0, q4_k, q5_0, q5_k,
  q6_k, q8_0`.
- Inkling-2-Mini Loom package model card:
  https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom — no mention of fp8 KV;
  the published package's KV is f16 (32 KiB/token, matching local package analysis:
  16 planes × 2048 B, 8 full-attention evaluations × 4 KiB f16).
- PyPI `hrx-loom` (Loom compiler + serving + Python SDK): latest 0.3.0, "compiles programs
  for CPUs, AMD GPUs, AMD NPUs, and Vulkan 1.3 devices"; "no ROCm SDK installation is
  required". https://pypi.org/project/hrx-loom/
- `stellaraccident` on GitHub = Stella Laurenzo (AMD, Seattle) — the Loom/HIP author;
  72 issues on `ROCm/hrx-system` tagged `[Loom][AMDGPU]`, mostly gfx11/gfx12 kernel bugs.
  https://github.com/stellaraccident ,
  https://github.com/ROCm/hrx-system/issues?q=is%3Aissue+label%3A%22Loom%22+author%3Astellaraccident
- Caution: the GitHub org `loom-lang` is an unrelated 2023 "Loom Virtual Machine" project
  (repo `loom-infra`), not the AMD Loom compiler. https://github.com/loom-lang

**Q1 conclusion:** upstream Loom has the fp8 *encode* primitives (and RDNA4/F8E4M3 WMMA)
but no KV-cache quantization feature, no fp8 KV option in `loom-serve`, and no published
fp8-KV Inkling package. The local plan (4-kernel fork of the Inkling package) is not
pre-empted by anything public.

## Q2. llama.cpp's Inkling-2-Mini KV footprint (loop architecture)

### Timeline & support status

- Architecture PRs: `Add Inkling 2 architecture` #32205 (2026-11-13, closed) →
  `Add support for the Inkling 2 architecture` #32217 (2026-11-13, **merged**) —
  https://github.com/ggml-org/llama.cpp/pull/32217
- Loop architecture: `Add support for the Inkling 2 loop architecture` #32694
  (2026-11-20, closed) → reopened as #32695 (2026-11-20, **open**, "In progress"):
  https://github.com/ggml-org/llama.cpp/pull/32695
- GGUF: https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF (merged into main tree).
- The Inkling-2-Mini README card itself documents the loop structure ("loop body with 3
  passes ... 12 iterations ... 36 message controller layers"), but gives no per-slot KV
  details.

### The key issue: #32768 — exact geometry + the per-pass KV problem

`[Feature]: Share kv cache between passes for inkling2_loop` —
https://github.com/ggml-org/llama.cpp/issues/32768 (Iximi-Ixus, opened 2026-11-21, open).
Verbatim geometry (my emphasis):

> inkling2_loop's attention is **8 global visits and 40 sliding-window (1024-token) visits
> over 24 layers** ... The 4 physical global layers (5, 11, 17, 23) each keep full KV;
> each of the 20 SWA layers (and the 4 global ones) is visited 2–3 times per pass ...
> Because **each loop cache slot gets its own KV stream**, the per-token cost is 8 full KV
> streams plus 40 fixed-size SWA streams ...
> - `n_embd` 4096, `n_head` 32, **`n_head_kv` 8**, **`head_dim` 128**
> - loop body `[6, 18)`, **3 passes** (core 12 layers; 24 with the 2 message-controller
>   layers at 6/7)
> - full attention layers 5, 11, 17, 23, `sliding_window` 0
> - all other layers `sliding_window` 1024

Footprint table from the same issue (1M tokens, 8 heads × 128 dim × K+V):

| | 40 SWA streams | 8 global streams | 44 total |
|---|---|---|---|
| q4_0 | 20.27 MiB | 8.54 GiB | 8.56 GiB |
| q8_0 | 40.53 MiB | 17.08 GiB | 17.12 GiB |
| f16 | 81.05 MiB | 32.15 GiB | 32.24 GiB |

and: "vLLM's `loop_share_cache` (PR #69028, merged 2026-11-21) makes a single KV entry
serve all 36 passes. SGLang's #51926 does the same. llama.cpp keeps a KV per cache slot,
so it carries 8× the global KV memory and recomputes the same attention 8× per pass.
This feature request is to share the global KV across the loop cache slots that read the
same physical layer — 16.99 GiB → 8.49 GiB for the global streams at q8_0/1M, with the
attention results unchanged."

Corroboration:
- vLLM #69028 (merged 2026-11-21):
  https://github.com/vllm-project/vllm/pull/69028
- SGLang #51926 (open): https://github.com/sgl-project/sglang/pull/51926
- ggml #32718 `Inkling 2: collocate per-pass KV state` (open, 2026-11-21) uses the same
  "48 attention visits (8 global + 40 SWA×20)" framing:
  https://github.com/ggml-org/llama.cpp/issues/32718

### What the code actually allocates

From `ggml-org/llama.cpp` main (fetched 2026-11-22):

- `src/models/inkling2.cpp` — `n_swa = hparams.attn_sliding_window[il]` (0 = full);
  `is_swa[il] = n_swa > 0`; `n_extent` is the table extent (1024) used by
  `attn_rel`/`rel_bias`; `hparams.swa = n_swa` in the attention metadata.
- `src/models/inkling2-loop.cpp` — the loop architecture "**shares the physical weights,
  each cache slot keeps its own KV and conv state**". So the 48 visit slots each own KV.
- `src/llama-kv-cache-iswa.cpp` — the hybrid cache sizes each SWA stream to the window:
  - l.73: `const auto size_swa = std::min(size_base, n_swa + n_ubatch);`
  - l.75–80: if `n_swa <= 0`, "Falling back to full-size SWA cache" (bug warning:
    "sliding window attention layers require n_swa > 0");
  - l.100: startup log `creating SWA KV cache, size = %.2f MiB ...`.

So on current master, a windowed visit slot is capped at `n_swa` (1024) tokens: its KV is
**fixed-size, not per-context-token**.

### Expected per-token KV on current master (derived; cross-checked vs #32768)

Per token, only the 8 global visit streams grow with context:
8 visits × 8 heads × 128 dim × 2 (K+V) = 16,384 elements/token.
- f16: 32.0 KiB/token
- q8_0 (1.03125 B/elem): ≈ 16.5 KiB/token
- q4_0 (0.53125 B/elem): ≈ 8.4 KiB/token

Cross-check: #32768's 1M-q8_0 number for 8 streams is 17.08 GiB ≈ 16.8 KiB/token —
consistent (GiB rounding). Plus the fixed 40 SWA streams ≈ 40.5 MiB (q8_0) / 81 MiB
(f16), independent of context.

### Reconciling the measured ~100–110 KiB/token at q8_0

- INFERENCE: 100–110 KiB/token ≈ 48 slots × ~2.06 KiB (q8_0 per slot) ≈ all 48 visit
  streams allocated full-length. That is *not* what current master does (it caps SWA
  slots at 1024). Likely explanations: (a) the test ran on a build from before the
  iswa/hybrid sizing or before #32217/#32695 landed (support merged 2026-11-13..21);
  (b) the full-size SWA fallback path (llama-kv-cache-iswa.cpp:75) was hit.
- **Action to disambiguate (no code change needed):** run the model and read the startup
  log lines (`llama-kv-cache-iswa.cpp:100` prints each SWA cache size; also look for the
  "Falling back to full-size SWA cache" warning at :79). 40 SWA streams × 1024 tokens
  should print ≈ 1 MiB each at q8_0, not ≈ 2 GiB.
- No public issue exists yet stating "windowed layers allocate full-length KV" for
  Inkling (searched `repo:ggml-org/llama.cpp inkling kv`, 2026-11-22). The user's
  measurement is the first such datapoint; #32768 and #32718 are the adjacent issues
  (per-pass sharing, collocation) but neither reports the full-length allocation itself.

### llama.cpp fp8 KV exists, but is broken on Vulkan (the R9700 path) as of 2026-11-22

- `--cache-type-k/--cache-type-v` accept `f8_e4m3` (tools/server/README.md: "e.g. f16,
  bf16, q8_0, q4_0, **f8_e4m3** ..."):
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Added 2026-10-29 (Vulkan, `f8_e4m3 KV cache for Vulkan`):
  https://github.com/ggml-org/llama.cpp/pull/27512
- 2026-11-10 (ROCm, `Add optional static per-tensor scales for fp8 KV cache`):
  https://github.com/ggml-org/llama.cpp/pull/28392 — "Run-time, static per-tensor scales
  are supported, but optional. This is to handle cases where the quantized range doesn't
  cover the input data range. ... No per-block scale plumbing is added. The existing fp8
  path remains saturating and OCP-compliant."
- Still open / broken on the non-CUDA backends:
  - #32315 `fp8 KV cache (-ctk/-ctv f8_e4m3) aborts at load on Vulkan` (2026-11-15, open):
    "cache_k view in Vulkan0 cannot run SET_ROWS ... no usable path"
    https://github.com/ggml-org/llama.cpp/issues/32315
  - #32270 `fp8 KV cache (-ctk/-ctv f8_e4m3) aborts on load with Metal` (2026-11-14, open)
    https://github.com/ggml-org/llama.cpp/issues/32270
  - #32288 `refuse fp8 KV cache types on backends without native fp8 support` (open)
    https://github.com/ggml-org/llama.cpp/pull/32288
  - #29791 `Add f8_e4m3 support for vulkan` (open, general vulkan fp8)
    https://github.com/ggml-org/llama.cpp/issues/29791
- Performance note (relevant to the 23.9 tok/s llama.cpp datapoint): #31802
  `Fused dequant for quantized KV in Flash Attention kernels` (open, 2026-11-07): the
  current quant-KV flash-attention path "runs dequantize as a separate kernel pass",
  "adds measurable decode overhead and extra VRAM".
  https://github.com/ggml-org/llama.cpp/issues/31802

**Q2 conclusion:** on current master the expected per-token KV is ~16.5 KiB/token (q8_0)
+ ~41 MiB fixed — not ~100 KiB/token. The measurement indicates full-length allocation of
all 48 visit slots (pre-windowing build or the full-size SWA fallback); the startup log
will confirm. The canonical open work is #32768 (cross-pass KV sharing, 2× global-KV
saving) with vLLM #69028 / SGLang #51926 as the prior art. llama.cpp f8_e4m3 KV exists
but aborts at load on Vulkan (the R9700's backend) as of 2026-11-22, so it is not a
usable fp8-KV path there today.

---

## Q3. Radiance `attn_local_rel`: what are `relk` and `pds`, and can it express
## Inkling's [16 × 1024] per-head rel_bias table?

Source: `radiance/docs/OPS.md` (public, fetched 2026-11-22; the Radiance engine docs
bundled with the radiance release — same tree as `abi/rad_builder.h`, `core/mem/kv.h`,
`docs/GUIDE.md`, `docs/PLUGIN.md`).

### The op, verbatim

Spec table row (OPS.md `Paged attention` section):

> | `attn_local_rel` | `M`(range) `head_dim` `n_head` `left` `right` `softcap`:f64 `cu_div`/opt `dtype` |
> | `q`, `k`, `v`, `relk`, `pds`w, `cu_seqlens` → `out` |

Full spec (OPS.md `attn_local_rel` section):

> `attn_local_rel` is local attention with a learned relative-position term. The
> parameters carry `left`, `right`, and `softcap`; the row's operands are `q`, `k`, `v`,
> `relk`, `pds` (a weight), and `cu_seqlens`, and the row writes `out`. The query is a
> prefix of a live sequence and the key and value are the row's own past: a key `j` is
> visible when `0 <= i - j <= left` (`right` must be 0). Per head, `qf = q *
> (head_dim^-0.5 / ln 2) * softplus(pds)` (softplus rounded to `pds`'s dtype, as the
> reference evaluates it on the parameter) and
>
>     score(i, j) = (qf . k[j] + qf . relk[i - j]) / softcap
>
> with a tanh saturation and the base's online softmax. `relk` is `[left + 1,
> n_head*head_dim]` and row `d` is the projected position at distance `d`: for a head at
> `h * head_dim`, the term is `qf[h*head_dim .. ] . relk[d, h*head_dim .. ]` (the upstream
> reference computes this in 12-query blocks over a 24-key window).

### What each piece means

- **`left` / `right`**: causal window — key `j` visible iff `0 ≤ i−j ≤ left`; `right`
  must be 0. So `left = 1023` gives a 1024-token causal extent, matching Inkling's
  `extent = 1024`.
- **`softcap`**: tanh saturation of the score, same family as Inkling's softcap.
- **`qf`**: the *scaled query*: `q` multiplied by `head_dim^-0.5 / ln 2` (log2-domain
  logit scaling) and by `softplus(pds)`. `qf` is used for **both** dots (key and relk).
- **`relk`**: `[left+1, n_head*head_dim]` — a **full head_dim-wide table per distance**.
  Row `d` is "the projected position at distance `d`": the bias added for key at distance
  `d` is the dot of the *full head-dim query* (scaled) with that row. This is
  Transformer-XL-style relative position: a per-distance vector in the same space as the
  query/key, not a low-rank side channel.
- **`pds`**: a **weight operand** (precomputed parameter, `w` in the table) whose
  `softplus` multiplies the query before both dots — a per-query-row gain. The docs do
  not state its exact shape/layout beyond "a weight" (UNVERIFIED: per-row [M] vector vs
  a table indexed by position; the equation reads it as a per-query-row scalar gain).

### Comparison with Inkling's actual relative bias (local kernel)

Local `work/kernels/g_ink_attention_flash2_ts2.loom`:
- l.190: `%rb_view = buffer.view %rel_bias[%origin] : buffer -> view<1024x16xf32>`
  — the table is **[extent=1024, n_rel=16]** per head, f32.
- l.327–329: for distance `d = qpos − kpos` (clamped to 0..1023; 0 outside),
  `bias = vector.dotf<reassoc|contract> %r16, rb_view[d]` — the dot of a **16-dim
  per-query vector `%r16`** (one 16-dim projection per head, from the `%r` buffer) with
  the **16-dim table row** for distance `d`.

So Inkling: `bias(i,j) = R_i · T_{i−j}` with `R_i ∈ R^16`, `T_d ∈ R^16` (both per head).
Radiance `attn_local_rel`: `bias(i,j) = qf_i · relk[i−j]` with `qf_i ∈ R^head_dim`
(128) and `relk[d] ∈ R^head_dim` (128).

**Verdict: `attn_local_rel` cannot express Inkling's table.**
- The relative term is a rank-`head_dim` (full-width) dot of the *attention query itself*
  (times a per-row scalar) with the distance table. Inkling's is a rank-16 dot of a
  *separate projection* of the token state with a 16-wide table.
- There is no operand to carry a separate bias query: the op's operands are exactly
  `q, k, v, relk, pds, cu_seqlens`.
- Matching would require `c·softplus(pds_i)·q_i · relk[d] = R_i · T_d` for all i, d —
  impossible for independent R, T matrices (and `pds` is only a scalar gain, so it cannot
  encode the 16-dim direction either).
- The causal extent (`left=1023`) and the tanh softcap *do* map cleanly; only the bias
  function is the gap.
- The paged (full-length) side has the opposite gap: `attn_paged` / `attn_paged_qrow`
  take **no bias operand at all** — the relative-position term exists only in
  `attn_local_rel`.
- Sinks: `attn_paged_sink` (and `attn_paged_qrow_sink`) accept `sinks` `[n_head]` f32 —
  "an extra un-normalized mass `exp(sink)` per head added to the softmax denominator":
  `p_j = exp(s_j) / (sum_j' exp(s_j') + exp(sink))`, `sink = 0` when the operand is
  absent. That matches Inkling's learned-sink behavior (the local kernel reads `%sinks`).
- Windowed full-context ops exist for the other parts: `attn_paged_anchor_window`
  ("a window that keeps an anchor: everything before `anchor` plus the last `window`
  keys"), `attn_local` (dense local attention).

**Implication for a hypothetical Radiance Inkling plugin:** the relative-bias op would
need an extension — e.g. an `attn_local_rel` variant with a separate low-rank bias query
(`relq` [M, n_head*n_rel] + `relk` [left+1, n_head*n_rel], `bias = relq[i]·relk[i−j]`)
— or a custom device kernel in the plugin library. Everything else (paged/full KV groups,
windowed groups, conv state groups, sinks, softcap) has a home.

## Q4. Radiance `--kv-cache-dtype` at the plane level: windowed groups and descale

### Current option values

`docs/GUIDE.md`:
- Option table: `--kv-cache-dtype` — "bf16 | i8 | fp8 (glm5next only)" (GUIDE.md,
  `kv-cache-dtype` entry).
- i8 description (GUIDE.md, "The int8 KV cache" section):
  "the engine scales each token-head block to int8, stores the int8 codes, and reads
  them back scaled" — per-token-per-head scales.
- fp8 description: "**fp8** is specific to GLM-5.3-Flash (`glm5next`): it narrows the
  latent-attention cache to E4M3 with descale 1" (GUIDE.md).
- 2.x refusal (GUIDE.md, "From 1.x" section):
  "`kv-cache-dtype: fp8_v4` and `k6_v4` are refused, and `fp8` is refused by
  every model but `glm5next` ... the memory cost of an i8 token is greater than the
  memory cost of a k6_v4 token ... the pool holds fewer of them".
- `k6_v4` / `fp8_v4` are the **1.x E4M3 cache forms**; the docs only reference them as
  refused legacy values (no 2.x spec for them): "k6_v4 and fp8 in this table are E4M3
  cache forms outside this build's kv-cache-dtype values" (GUIDE.md, R9700 table note).

### Per-token row layout and descale granularity

`docs/OPS.md` ("The KV cache operand" section):

- Row layout: a token's row per head is K then V; "under the int8 cache the two f16
  scales after them" — concretely from `abi/rad_builder.h`:
  - `[2HD, 2HD + 2)` K's scale (**the head's absmax / 127**)
  - `[2HD + 2, 2HD + 4)` V's scale (absmax / 127)
  - `rad_kv_row_elems(dtype, head_dim) = 2*head_dim + (dtype == RAD_I8 ? 4 : 0)`
- i8 quantization (OPS.md): the code is `rint(x / scale)` clamped to ±127; "a value is
  `code * scale`"; scale is f16 (max ≤ 515, the f16 ceiling).
- E4M3 groups: "E4M3 groups (GLM-5.3's latent cache) hold **one code per element, at
  `kv_store`'s `k_scale` / `v_scale`, 1 when absent**" — i.e. **per-tensor scalars**
  passed to `kv_store` (f64 parameters, optional), and the default **descale = 1 is an
  unscaled e4m3 cache** — the same mode the local plan wants for Loom.
- i8 windowed attention kernels read the scales from the row: "Descale is **not** read"
  (i.e. the `k_descale`/`v_descale` attention operands are unused for i8 — the per-token
  per-head f16 scales ride in the cache row).
- `kv_store` signature: `kv_store(M, head_dim, n_head_kv, block_size, kv_dtype,
  k_scale:f64/opt, v_scale:f64/opt)`; `qkv_norm_rope_kv_store` is the fused variant.
- fp8 bytes are **OCP E4M3** (`e4m3fn`, bias 7, max 448) engine-wide: "A card whose fp8
  is `e4m3fnuz` (gfx942) converts weights in its `relayout` hook ... and keeps
  activations and KV in OCP bytes, or converts at its own boundaries" (docs/PLUGIN.md).
  gfx1201 is standard e4m3fn, so no conversion (INFERENCE: PLUGIN.md only singles out
  gfx942 as fnuz; the local Loom D1 already establishes OCP-fn encode on gfx1201).
- Measured quality of i8 KV on the *R9700* (GUIDE.md R9700 table, Qwen3.8-27B, 2×R9700,
  245K trace): **mean KL 0.000436, top-1 99.37%** (vs f32 baseline) — the published
  RDNA4 KV-quant datapoint in this tree.

**Descale granularity summary (current build):**
- i8: **per-token, per-head** f16 scales, inline in the cache row (2 extra f16 per head
  per token).
- E4M3 (glm5next latent cache only): **per-tensor** (`kv_store` scalars; default 1 =
  unscaled).
- There is **no per-block (128-element) KV descale** anywhere in the current KV plane
  model; the attention-side `k_descale`/`v_descale` operands exist in the paged op
  signatures but are unused for i8 (scales are in-row) — INFERENCE: they exist for
  E4M3-style per-tensor descales passed from the plugin.

### Plane-level windowed KV groups — does window=X allocate X cells?

`abi/rad_builder.h` (KV group declaration API — what an architecture plugin calls):

```c
enum {
    RAD_KV_FULL   = 0,   /* paged, per-token, growing -- full attention */
    RAD_KV_WINDOW = 1,   /* paged, per-token, bounded by the window */
    RAD_KV_LINEAR = 2,   /* per-sequence, fixed size -- GDN recurrent state */
    RAD_KV_CONV   = 3,   /* per-sequence, a rolling window of width-1 + num_spec entries */
    RAD_KV_RING   = 4    /* R-SWA: everything up to the prompt + a ring of W slots */
};

typedef struct RadKVGroupDecl {
    int      kind;            /* RAD_KV_* */
    uint32_t dtype;
    int64_t  window;          /* RAD_KV_WINDOW: the window; RAD_KV_RING: the ring's W */
    int64_t  n_head_kv;
    int64_t  head_dim;
    int64_t  state_dim[2];    /* RAD_KV_LINEAR */
    int64_t  conv_width;      /* RAD_KV_CONV */
    /* block size is taken from the resolved attention kernel at declare */
} RadKVGroupDecl;
rad_kvgroup rad_decl_kv_group(RadBuilder* b, const char* name, const RadKVGroupDecl* d);
int rad_bind_layer_kv(RadBuilder* b, int layer, rad_kvgroup g);
```

and: "A model that serves a **fixed sliding window declares RAD_KV_WINDOW** instead"
(of RAD_KV_RING).

`core/mem/kv.h` (the allocation math):
- "A windowed group is a fixed sliding window: **blocks below the window are
  recycled**" and "A fixed sliding window keeps its last W tokens: its table starts at
  the head of the window, and blocks leave from the front."
- Caps: `window_seq_cap = window_blocks` (per sequence), `window_pool_cap =
  max_seqs * window_blocks + step margin` (pool).

**Answer: yes.** A paged group declared `RAD_KV_WINDOW` with `window = X` allocates
only ≈ X tokens per sequence (+ one step of margin); the pool is sized
`max_seqs × (X + step)`. Blocks older than the window are recycled in place. This is
exactly the Loom "40 windowed evaluations cost a fixed 1024-token window" behavior, and
exactly what a hypothetical Inkling plugin would declare for its 40 SWA visit groups
(`window=1024`) vs 8 full visit groups (`RAD_KV_FULL`, `window=0`).

### Assessment: could a hypothetical Radiance Inkling plugin get 4×192K more cheaply
### than porting 4 Loom kernels?

Pool arithmetic (same as local plan D6): only the 8 global visit groups scale with
context. 4 rows × 192K × 8 visits × 8 heads × 128 dim × (K+V) = 12.0 GiB at bf16,
**6.0 GiB at one-byte codes** (e4m3 or i8). The 40 SWA groups cost a fixed
4 × 1024 × 8 × 128 × 2 × 40 ≈ 33.5 MiB (bf16) regardless of 192K context. So the
*memory* answer is yes — Radiance's windowed groups achieve the same pool shape as the
local Loom fork, and it has real fp8-ish KV (i8 with per-token-per-head scales; E4M3
latent cache at descale 1 for GLM-5.3).

But the *effort* answer is no, on current public material:
1. **No Inkling architecture plugin exists** (the in-tree plugins are llama, qwen35,
   hyv3, glm5next, clef, etc. — docs/ARCHITECTURES.md).
2. **`attn_local_rel` cannot express the [16, 1024] rel_bias** (Q3) — an op extension
   or custom device kernel is required.
3. The loop architecture (3 passes over 12 layers + 24 message-controller layers,
   conv-state per visit) needs a new plugin graph regardless; the KV groups themselves
   are the easy part.
4. The E4M3 KV mode is currently **refused by every model but glm5next** (GUIDE.md), and
   the only published E4M3 KV (GLM-5.3 latent cache) runs at descale 1 — i.e. an
   Inkling plugin would also be the first consumer of unscaled E4M3 KV for a
   full-attention stream.
5. Local plan's own conclusion stands: "Radiance (alternative, not chosen): has fp8 KV
   and the right primitives but no Inkling architecture plugin; a full model port is a
   larger bet than 4 kernels" (FP8-KV-PLAN.md).

---

## Q5. Published fp8 KV practice: what quality loss do implementations report,
## and is quantizing K to unscaled e4m3 while leaving V f16 a thing anyone does?

### 1. vLLM — quantized KV cache docs (the closest public spec to "unscaled e4m3 KV")

https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/ (page dated
2026-11-02):

- Supported KV types include `fp8_e4m3` on CUDA and **ROCm** (and `fp8_e5m2` on CUDA).
- Scale granularity: **per-tensor or per-head** (per-channel for K, per-token for V —
  the KIVI-style asymmetric forms are the documented axes).
- **No calibration needed by default: "when no calibration is performed, vLLM defaults
  to a scale of 1.0"** — i.e. the default public fp8 KV mode is exactly *unscaled e4m3*.
- Inkling-relevant warning, verbatim: "**some attention layer types (e.g. sliding
  window) are more sensitive to KV cache quantization**", with a flag to skip quantizing
  selected layers. This is the public documentation explicitly flagging windowed layers
  as the fragile ones — 20 of Inkling's 24 physical layers are windowed.

### 2. vLLM PR #54705 — Inkling-specific fp8 e4m3 KV (the key public Inkling datapoint)

https://github.com/vllm-project/vllm/pull/54705 (drkm-eng, opened 2026-09-01, open;
SM100/B200). Design: per-tensor K/V scales, clamp-at-store quantization, descale folded
into `softmax_scale` (K) and a post-matmul V rescale; "no per-head or per-token scales".
Measured effects (from the PR body):
- **Parity** with bf16 KV on GSM8K, MMLU, IFEval, HumanEval, NIAH (1M, 27/27), tool
  replay.
- **MATH-500: −4.2 points at unity scales (1.0/1.0)**.
- Root cause found: **V outliers in the global-attention layers exceed e4m3 range at
  unity scale — max |V| measured 1272 vs the e4m3 ceiling of 448** (K fits fine at
  unity scale).
- A calibrated **per-tensor `v_scale = 3.0` recovers about half** (37.7 → 39.7 vs bf16
  41.9 on MATH-500).
- Bytes: "Halves the attention KV cache bytes (7,168 -> 3,584 bytes/token/rank at TP4;
  the marginal per-token cost is carried by the 7 full-attention layers at 1,024
  bytes/token/layer, while the 35 sliding-window layers hold only their 512-token
  window)" — INFERENCE: the 7/35 and 512 figures in the PR body do not match the
  geometry established by #32768 and the local kernels (8 global visits, 40 SWA visits,
  extent 1024); treat the PR's layer/window counts as inaccurate and the measured
  accuracy + V-outlier findings as the load-bearing content.
- Deployment: verified 1M-context serving; capacity gains +5.9%..+73% depending on
  config.

This is the **only public Inkling fp8-KV accuracy measurement** found. Its headline:
for Inkling, **V (not K) is the stream that breaks at unscaled e4m3** — the opposite of
the generic "K is more sensitive" rule, and consistent with the local plan's D4
preconditions (K hard-bounded at 22.627; V unit-RMS after `rsqrt(mean(V²)+eps)`).
UNVERIFIED: why vLLM measured |V| up to 1272 if V is RMS-normalized before caching —
the local gate (histogram ≥99.9% of |K|, |V| in [2⁻⁶, 448]) is exactly the check that
resolves this; it should be run **separately for K and V**.

### 3. KIVI (the canonical K-vs-V sensitivity paper, cited by the above)

https://arxiv.org/abs/2402.02750 (2024-02): "the key cache should be quantized
**per-channel** while the value cache should be quantized **per-token**" — the standard
public statement that **K is the sensitive stream** (its outliers are channel-bound and
need per-channel scaling) and V tolerates coarser (per-token) treatment. At 2 bits
KIVI keeps ~4× batch-size growth. For 8-bit e4m3 the pressure is 2× lower, which is why
FP8 KV is broadly treated as a low-risk half (below).

### 4. TensorRT-LLM — fp8 KV guidance

- Blog: https://nvidia.github.io/TensorRT-LLM/blogs/quantization-in-TRT-LLM.html —
  "FP8 KV cache is recommended over Int8 KV cache because the former has **lower
  accuracy impact** ... in most tested cases" (10+ LLMs, Hopper/Ada); 2–3× batch size.
- Docs: https://nvidia.github.io/TensorRT-LLM/features/quantization.html — fp8 KV is
  enabled via `KvCacheConfig(dtype='fp8')`, manual/optional, with separate K and V
  handling.

### 5. llama.cpp — fp8 KV semantics (the other non-CUDA public implementation)

- `f8_e4m3` KV via `--cache-type-k/v` (tools/server/README.md), added 2026-10-29
  (#27512, Vulkan) and 2026-11-10 (#28392, ROCm + optional static per-tensor scales).
- #28392 verbatim: "Run-time, static **per-tensor** scales are supported, but
  optional. ... **No per-block scale plumbing is added. The existing fp8 path remains
  saturating and OCP-compliant.**" — i.e. the public non-CUDA fp8 KV mode is *saturating
  unscaled e4m3* by default, with an optional per-tensor scale as a safety valve.
- Status on the R9700's backend (Vulkan) as of 2026-11-22: aborts at load (#32315);
  see Q2.

### 6. Radiance — the only published RDNA4 KV-quant numbers in this tree

GUIDE.md R9700 tables (2×R9700, Qwen3.8-27B, 245K-token trace): i8 KV (per-token,
per-head f16 scales): **mean KL 0.000436, top-1 99.37%**. The E4M3 cache forms
(`k6_v4`, `fp8` — 1.x names, refused in 2.x) sit at mean KL ≈ 0.0396–0.0402 in the
same tables, i.e. visibly worse than i8 on that workload. No per-K/per-V split is
published.

### Synthesis — what the public record says about "K unscaled e4m3, V f16"

1. **Unscaled e4m3 KV is a shipped default, not an experiment**: vLLM's no-calibration
   default is scale 1.0; llama.cpp's fp8 KV is saturating by default; Radiance's
   GLM-5.3 latent cache is E4M3 at descale 1. So the *mode* of the local plan (D4:
   unscaled e4m3, zero extra bytes) is mainstream.
2. **The generic rule is "K is more sensitive"** (KIVI: per-channel K). At 8 bits this
   usually costs nothing.
3. **Inkling-specific public evidence inverts the risk onto V**: vLLM #54705 measured
   parity on 6 suites with the only loss (MATH-500 −4.2) traced to **V clipping at
   unity scale (max 1272 vs 448)**; a per-tensor V scale recovers most of it. K at
   unity scale was fine in that measurement.
4. **"K fp8 + V f16" as a split dtype**: no public implementation found that ships
   exactly this split for a decoder model. The public implementations do (a) both
   streams fp8 (vLLM, TRT-LLM, llama.cpp default), (b) both streams with independent
   per-tensor scales (vLLM #54705, llama.cpp #28392), or (c) per-tensor-vs-per-head
   granularity choices (vLLM docs). An asymmetric *dtype* split (K=e4m3, V=bf16) is
   therefore a novel configuration — but it is the **directly indicated mitigation**
   from the only public Inkling fp8-KV accuracy data: it removes the measured failure
   mode (V clipping) at the cost of halving, not doubling, the KV byte saving
   (8 global visits: K-only e4m3 saves 16 KiB→12 KiB/token instead of 32→16).
   INFERENCE: given Loom's D4 precondition that V is unit-RMS at write time, V may in
   fact fit unscaled e4m3 in Loom's pipeline (the vLLM outlier measurement may
   reflect a different V pre-processing order — UNVERIFIED, needs the local
   histogram gate); if the gate passes for V, full e4m3 K+V is the public-evidence-
   supported maximum saving.
5. **Windowed layers**: vLLM's docs explicitly flag sliding-window layers as more
   sensitive to KV quantization (skip-layers flag). For Inkling the 40 windowed visits
   cost a *fixed* 1024-window regardless of dtype — a conservative configuration could
   leave windowed-visit KV at f16 and quantize only the 8 global visits (where 100% of
   the per-context bytes live), which would also sidestep that sensitivity. No public
   Inkling deployment found has done exactly this.

## Cross-cutting takeaways for the local plan

- **D4 (unscaled e4m3) is the public default mode everywhere** (vLLM scale-1.0
  default, llama.cpp saturating OCP default, Radiance GLM descale-1). The local plan
  is not exotic; the differentiator is Inkling's V-outlier risk, which the local
  histogram gate addresses — run it per-stream (K, V separately).
- **The llama.cpp rejection is corroborated by public data**: current master's expected
  per-token KV is ~16.5 KiB (q8_0), not the measured ~100–110 KiB (full-length
  allocation artifact, pre-windowing build or fallback); and llama.cpp f8_e4m3 KV is
  broken on Vulkan as of 2026-11-22 (#32315), so it cannot even be used as a control.
- **The Radiance route is viable on memory math but blocked on the model plugin + op
  gap** (no Inkling plugin; `attn_local_rel` cannot express the [16,1024] bias; E4M3
  KV refused outside glm5next). The "4 kernels" Loom fork remains the smaller bet, as
  the local plan concludes.
- **A ready-made follow-up experiment the public data supports**: if the V histogram
  gate fails, the public-mitigation ladder is (1) per-tensor V scale (vLLM #54705
  found v_scale≈3.0 ≈ recovers most of MATH-500), (2) K-only e4m3 with V f16 (novel
  split, halves the saving), (3) f16 windowed visits + e4m3 global visits (sidesteps
  the SWA-sensitivity flag).

## Sources (all fetched 2026-11-22)

GitHub — ROCm/hrx-system:
- https://github.com/ROCm/hrx-system (repo; loom/ tree; serving docs; kernel tests)
- https://github.com/ROCm/hrx-system/pull/842 (FP8 encoding, 2026-09-22)
- https://github.com/ROCm/hrx-system/pull/1243 (fp8 conversion + WMMA, 2026-10-05)
- https://github.com/ROCm/hrx-system/pull/1725 (fp8 encoding, 2026-10-14)
- https://github.com/ROCm/hrx-system/pull/2657 (native FP8 RDNA4, 2026-11-05)
- https://github.com/ROCm/hrx-system/pull/3278 (fp8 constant folding, 2026-11-14)
- https://github.com/ROCm/hrx-system/issues/3487 (gfx12 WMMA layout, closed; 0.2.0→0.3.0)
- https://github.com/ROCm/hrx-system/blob/main/loom/docs/src/serving/model-documents.md
- https://github.com/search?q=repo%3AROCm%2Fhrx-system+fp8+kv&type=issues (no fp8-KV hits)

GitHub — loom-fun / HF / PyPI:
- https://github.com/loom-fun (org)
- https://github.com/loom-fun/loom-skills/blob/main/skills/loom-kb/facet/kv-le2/README.md
- https://github.com/loom-fun/loom-skills/tree/main/skills/loom-kb/quant
- https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom
- https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF
- https://pypi.org/project/hrx-loom/ (0.3.0)
- https://github.com/stellaraccident (Stella Laurenzo, AMD)
- https://github.com/loom-lang (unrelated 2023 VM project — disambiguation)

GitHub — ggml-org/llama.cpp:
- https://github.com/ggml-org/llama.cpp/pull/32205 , /pull/32217 (arch, merged 2026-11-13)
- https://github.com/ggml-org/llama.cpp/pull/32694 , /pull/32695 (loop arch, open)
- https://github.com/ggml-org/llama.cpp/issues/32768 (loop_share_cache; geometry table)
- https://github.com/ggml-org/llama.cpp/issues/32718 (collocate per-pass KV)
- https://github.com/ggml-org/llama.cpp/issues/32785 (KV locality vs -ot)
- https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache-iswa.cpp (l.73–100)
- https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md (f8_e4m3 -ctk/-ctv)
- https://github.com/ggml-org/llama.cpp/pull/27512 (f8_e4m3 KV Vulkan, merged 2026-10-29)
- https://github.com/ggml-org/llama.cpp/pull/28392 (per-tensor scales, merged 2026-11-10)
- https://github.com/ggml-org/llama.cpp/issues/32315 (Vulkan f8 KV abort, open)
- https://github.com/ggml-org/llama.cpp/issues/32270 (Metal f8 KV abort, open)
- https://github.com/ggml-org/llama.cpp/pull/32288 (refuse fp8 KV w/o native fp8, open)
- https://github.com/ggml-org/llama.cpp/issues/29791 (vulkan fp8, open)
- https://github.com/ggml-org/llama.cpp/issues/31802 (fused dequant, open)

GitHub — vllm / sglang:
- https://github.com/vllm-project/vllm/pull/54705 (Inkling fp8 e4m3 KV, open, 2026-09-01)
- https://github.com/vllm-project/vllm/pull/69028 (loop_share_cache, merged 2026-11-21)
- https://github.com/sgl-project/sglang/pull/51926 (Inkling loop_share, open)

Docs / papers:
- https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/ (2026-11-02)
- https://nvidia.github.io/TensorRT-LLM/blogs/quantization-in-TRT-LLM.html
- https://nvidia.github.io/TensorRT-LLM/features/quantization.html
- https://arxiv.org/abs/2402.02750 (KIVI, 2024-02)

Local anchors (not URLs):
- [project-home]/projects/inkling/kernel-autotune/FP8-KV-PLAN.md (D1–D6)
- [project-home]/projects/inkling/work/kernels/g_ink_attention_flash2_ts2.loom
  (l.8, l.190, l.315–330: %rel_bias view<1024x16xf32>, %r16 dot per distance)
- Radiance tree (public docs/abi/core): docs/OPS.md (attn_local_rel spec, "The KV
  cache operand"), docs/GUIDE.md (kv-cache-dtype, R9700 tables), docs/PLUGIN.md
  (OCP E4M3 note), docs/ARCHITECTURES.md (plugin list), abi/rad_builder.h
  (RadKVGroupDecl, rad_kv_row_elems), core/mem/kv.h (window caps)

UNVERIFIED items (do not act on without checking):
1. `pds` operand shape in `attn_local_rel` (docs mark it a weight; equation reads as a
   per-query-row scalar gain; exact layout not stated).
2. Why vLLM #54705 measured |V| up to 1272 given RMS-normalized V in the architecture
   (pre-processing order difference vs Loom's write path).
3. vLLM #54705's "7 full / 35 SWA / 512-token window" layer counts (inconsistent with
   #32768 + local kernels: 8 global visits / 40 SWA visits / extent 1024).
4. Whether the user's ~100–110 KiB/token llama.cpp measurement was a pre-windowing
   build or the full-size SWA fallback (startup log will disambiguate).
5. gfx1201 e4m3 being exactly OCP e4m3fn in Radiance's OCP-byte contract (PLUGIN.md
   only names gfx942 as fnuz; local Loom D1 establishes OCP-fn on gfx1201).
