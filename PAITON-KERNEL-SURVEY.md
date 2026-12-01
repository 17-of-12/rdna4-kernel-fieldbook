# Paiton Inkling-2-Mini kernel survey (static)

Date: 2026-11-26. Target of interest: gfx1201 (R9700) attention/GDN kernels for the
`loom-fun/unsloth-Inkling-2-Mini-loom` RDNA4 port.

## Provenance and terms — read first

| Item | Value |
| --- | --- |
| Image | `ghcr.io/eliovp/paiton-vllm-plugin:inkling-2-mini-rdna4-v1.0.0` |
| Digest | `sha256:2c4d4ae8c1c22459fdc85ce0056116c979b3786f123c5044f5dda806dfff61c7` |
| Layer holding kernels | `sha256:d367c9f765e9…` (4.0 MB) |
| Repo | `Eliovp-BV/paiton-vllm-plugin`, Apache-2.0 |
| Weights / model code | Thinking Machines, Apache-2.0 |
| Compiled libraries | **No license grant stated.** `NOTICE.md`: "The image contains Paiton's compiled libraries for gfx1201 and gfx1200 … The compiler source is private and not part of the image." |

No EULA or anti-reverse-engineering clause was found in the repo, the model NOTICE, or
the image metadata. The plugin and the vendored vLLM Inkling 2 model code are
Apache-2.0. What is *not* granted is any right to redistribute the compiled `.so` files
or to present a derived implementation as authorised.

Boundary worth respecting: studying published binaries to understand technique is one
thing; shipping a reimplementation traceable to them is another. Prefer using this
survey to validate independently-derived designs against the measured shape of these
kernels, and cite nothing as copied code.

## Build provenance (from `MANIFEST.json` inside the image)

```
-O3 -std=c++20 --offload-arch=gfx1201 --offload-arch=gfx1200
-ffp-contract=off -fPIC -shared -Wl -s        # DFlash2 + sequencer add -ldl
```

- `-ffp-contract=off`: no FMA contraction, i.e. they deliberately pinned summation
  order for bitwise reproducibility. Relevant to our correctness gates.
- Stripped. Internal namespaces only: everything is `(anonymous namespace)`.
- Two targets per library, gfx1201 + gfx1200. The sequencer has no device code.

## What is in each library

| lib | bytes | kernels | device code |
| --- | ---: | ---: | --- |
| `inkling2_moe` | 4,752,544 | 131 | yes |
| `inkling2_ops` | 2,869,872 | 69 | yes |
| `inkling2_attn` | 1,803,592 | 35 | yes |
| `inkling2_dflash2` | 709,568 | 25 | yes |
| `inkling2_dspark` | 174,128 | 11 | yes |
| `inkling2_vision` | 203,088 | 10 | yes |
| `inkling2_step` | 21,784 | 0 | **host only** (sequencer) |

Total 281 kernels. Full table with VGPR/SGPR/LDS/kernarg per kernel:
`[user-home]/projects/paiton-kernels/kernels.csv`.

## Headline findings

1. **WMMA only, no MFMA.** RDNA4 matrix math is `v_wmma_*`; there is not a single
   `v_mfma` instruction in any of the 281 kernels. Do not port CDNA MFMA idioms here.

2. **Only three WMMA shapes are used**, all 16x16x16:

   | instruction | attn | moe | ops | vision | dflash2 | dspark |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | `v_wmma_f32_16x16x16_bf16` | 820 | 5720 | 1152 | 80 | 608 | 520 |
   | `v_wmma_f32_16x16x16_fp8_fp8` | 224 | 600 | – | – | – | – |
   | `v_wmma_i32_16x16x16_iu8` | 64 | – | – | – | 64 | – |

   BF16 is the workhorse; FP8 appears only on the attention and MoE paths (prefill);
   INT8 `iu8` appears only in attention + the DFlash2 drafter, consistent with the
   4-bit/int8 KV cache and drafter quantisation. No `v_dot2`/`v_dot4`/`v_dot8`.

3. **All 281 kernels are wave32.** No wave64 instantiations at all.

4. **gfx1201 and gfx1200 are opcode-identical.** Verified per kernel on attn (35/35),
   moe (131/131) and ops (69/69): the instruction streams match exactly. The `.so`
   sha256 differs only because of embedded identity metadata. Practical consequence for
   the port: **you may not need separate RDNA4 twins at all** — one emission covers both
   parts. This is the single most useful fact here relative to `KERNEL-PORT.md`, whose
   premise is 53 `_rdna4` twin variants and `_rdna4`-specific failure modes.

5. **Register pressure is deliberate and maximal.** Max VGPR 256 (the architectural
   ceiling for wave32), max SGPR 107, max LDS 65,536 bytes (the full per-workgroup LDS).

6. **No `reqd_workgroup_size` is declared** on any kernel. Workgroup size is chosen at
   launch in host code. `max_flat_workgroup_size` splits into two clusters:
   32 (120 kernels — single-wavefront, decode-shaped) and 256 (114 kernels), with
   192/288/384/512/768/1024 for prefill-shaped work.

## Attention library — the part that maps onto our failure

Kernel families, with resource shape (gfx1201):

```
prologue / prologue4          104/98 VGPR,  0 LDS     scale + init
kv_write / kv_write4 / kv_write8  166 / 200 / 186 VGPR,  0 LDS
attention4                    250 VGPR, 103 SGPR, 25,856 LDS
attention8<1,true>            210 VGPR, 107 SGPR, 50,688 LDS
attention8<1,false>           193 VGPR,  90 SGPR, 19,968 LDS
attention8<2,false>           180 VGPR,  81 SGPR, 39,936 LDS
attention_t1<5 bools>         246-256 VGPR, 32,256-44,544 LDS  (14 instantiations)
attention_t2<5 bools>         190-234 VGPR, 56,320-60,416 LDS  (8 instantiations)
combine / combine4             91 / 83 VGPR,  0 LDS
draft_context                 180 VGPR,  0 LDS
prepare                         5 VGPR
```

Structure this reveals:

- It is **not** one monolithic flash-attention kernel. It is a split-K /
  flash-decoding decomposition: `prologue` → `attention_t1|t2|4|8` → `combine`.
  The `combine` kernels carry no LDS and ~90 VGPR — they are the merge of partial
  softmax numerators/denominators across K splits. Our port's `_partial` family is
  the analogue.
- **Important correction on what the LDS holds.** A follow-up pass decomposed
  `attention8<1,false>`'s 19,968 B exactly as 6 waves × 3,328 B: 12,288 accumulator/bf16
  transpose + 6,144 **P transpose** + two 768 B row-max/row-sum reduction slots. That is
  per-wave scratch, **not a KV tile**. KV operands reach the WMMA A side by
  `global_load_b64`/`global_load_b128` into VGPRs. By contrast `attention_t1` (44,544 B)
  *does* stage tiles in LDS and feeds them to WMMA A directly (42 `ds_load_b128` vs 4).
  So the library ships two designs: fp8 keeps KV in registers and transposes only P;
  bf16 stages tiles in LDS.
- **There is no sliding-window kernel family.** The window is a runtime per-workgroup
  `(lo, hi)` pair read as a `b64` from an `int const*` kernarg table (offset 104 for
  `t1`/`t2`, 88 for `attention8`, 72 for `attention4`), indexed by `workgroup_id_y` × 4.
  Full and windowed layers share the same kernels. The `min(x, 0x401)` clamp seen in 20 of
  22 t1/t2 and all `attention8`/`attention4` is the **relative-position table** bound:
  `PaitonInkling2AttnRelTableBytes()` returns `0x8040` = 1024 × 32 + 64, matching
  `rel_proj bf16 (16, 1024)`. It is not a KV window.
- **KV cache writing is a separate kernel family in three quantisations**
  (`kv_write` bf16, `kv_write4` 4-bit, `kv_write8` fp8/int8), all with **zero LDS and
  166–200 VGPR** — pure streaming, no shared-memory staging. This is how they reach
  1,048,576 tokens with `kv4` as the default format.
- `attention_t1` vs `attention_t2` track LDS: t1 32–44 KB, t2 56–60 KB. Consistent with
  two different KV tile depths rather than two architectures.
- The five `bool` template parameters of `attention_t1/t2`; `attention8<int N, bool>`
  carries a head-group width. `attention4` is a non-template variant. Exact meaning is
  not recoverable from symbols alone — it would need the host dispatch logic.

## Ops library — the GDN / SSM side

```
lm_head_kernel          12
conv_mix_kernel          8      short_conv_flat_kernel   4
conv_mix_ctrl_kernel     8      short_conv_kv_kernel     2
attn_res_kernel          8      short_conv_kernel        1
linear_segs_kernel       5      seq_metadata_kernel      1
linear_kernel            5      rms_norm_kernel          1
rows_segs_kernel         4      pair_rms_norm_kernel     1
linear_staged_kernel     4
```

`conv_mix` / `short_conv*` / `attn_res` are the **short convolution and gated plane
mixing**, matching `PaitonInkling2OpsConvPadded` in the manifest ("conv-state blocks with
padding"). `pair_rms_norm` is the two-stream normalisation.

A later pass corrected an over-read here: these are **not** a gated-delta-net. Inkling-2-Mini
appears to have no GDN layers at all — 8 full-attention + 40 sliding-window = 48 = every
layer evaluation, so no layer is left to carry a delta rule. Loom's program confirms it:
174 `kernel.def`s, and every `gdn` identifier is either speculative-span bookkeeping
(`g_gdn_slots`, `g_gdn_publish`, `g_gdn_span`) or the MoE **g**rouped-**d**ow**n** GEMM
(`g_moe_gdn_*`, operand `%m_dn_N`, K=1152). Loom's actual conv path is `g_ink_sconv_*`
(K=4 taps, 3-deep f32 history in the arena) plus `g_ink_mix2..5` / `g_ink_ctrl_apply`.
The structural mapping to Paiton is `conv_mix_kernel<N>` ↔ `g_ink_mix*` and
`conv_mix_ctrl_kernel` ↔ `g_ink_ctrl_apply` — matched by structure, not by name.

## MoE library — quantised expert path

```
gemm_kernel 82   gemm_staged_kernel 16   gemm_codes_kernel 4   layer_chain_kernel 4
situ_quant_kernel 3   quant_x_kernel 3   prologue_kernel 3
gu_situ_kernel 2   gu_situ_mx_kernel 2   fetch_rule_kernel 2
down_sum_kernel 2   down_combine_kernel 2   down_combine_mx_kernel 2   route_kernel 1
```

- `gemm_codes_kernel` matches the manifest note that "decode kernels … decode the codes
  through a table" — a codebook/table decode inside the GEMM rather than a separate
  dequant pass. Outputs are claimed bitwise-equal to the previous build.
- `gu_situ` = gate+up fused with SiTU activation; `_mx` variants are microscaling.
- `down_combine` instead of a plain down GEMM implies the expert reduction is fused.

## Drafter libraries

`dflash2` and `dspark` are Markov-style drafters (`markov_step_kernel`,
`markov_context_kernel`, `markov_argmax_kernel`, `token_probs_kernel`, `fold_kernel`,
`top16_kernel`, plus their own `attn::attention_t1` and `attn::prologue`). The manifest
records `top16_kernel` going from 417 µs to 31 µs launch cost by doing the top-16 in two
scans — a dispatch-overhead win, not an arithmetic one.

## The sequencer, decompiled (REA + Ghidra 12.2)

Correction to an earlier draft of this survey: `inkling2_step` is **not** opaque. It is
stripped of static symbols but its ABI is exported, and REA 6.10.1 with Ghidra 12.2
decompiles it cleanly. Reproduce with `rea_open_binary` then
`rea_procedure_pseudo_code` on `PaitonInkling2StepForward` (7,179 bytes).

Exported ABI (via `--dyn-syms`, unchanged by `-Wl -s`):

```
PaitonInkling2StepAbiVersion   PaitonInkling2StepPrepare    PaitonInkling2StepForward
PaitonInkling2StepSizes        PaitonInkling2StepVisits     PaitonInkling2StepRelease
PaitonInkling2StepVisitOf      PaitonInkling2StepWorkspaceBytes   PaitonInkling2StepCalls
```

### Four dispatch counters — the per-step tally, free

`PaitonInkling2StepForward` increments four 64-bit counters in its context struct and
`PaitonInkling2StepCalls` returns them verbatim:

```
void PaitonInkling2StepCalls(long ctx, undefined8 *out)
{
  out[0] = *(undefined8 *)(ctx + 0x2260);   // primary kernel launches
  out[1] = *(undefined8 *)(ctx + 0x2268);   // ops/GDN tail launches
  out[2] = *(undefined8 *)(ctx + 0x2270);   // MoE launches
  out[3] = *(undefined8 *)(ctx + 0x2278);   // hipMemcpyAsync calls
}
```

That answers "how many kernels per token" **through the published ABI**, with no
reverse engineering and no profiler. Paiton is unreachable by rocprofv3 anyway, which is
exactly our situation with Loom on KFD user queues — so this is directly transplantable
as a technique: instrument our own sequencer with four counters and expose them.

Static counts in the decompiled body: 36 increment sites on `+0x2260`, 6 on `+0x2268`,
6 on `+0x2270`, 6 on `+0x2278`. These are **control-flow sites, not per-visit counts** —
actual per-token numbers need a GPU run.

### Structure

- One loop over layer *visits*, index at `ctx+0x1f50 + i*8`, per-visit descriptor stride
  `0x48` (72 bytes) in a caller array.
- 17 distinct vtable slots dispatch indirectly (`ctx+0x1e60` … `ctx+0x1f48`), so kernel
  selection is data-driven, not compiled in. Two variants of several calls exist
  (`0x1e80`/`0x1e88`, `0x1ec0`/`0x1ec8`, `0x1ef8`/`0x1f00`) picked by feature bits.
- Three attention code paths selected by a mode field at `ctx+0x1e40` (values 0, 1, 2).
- K/V plane count is `1` or `3` depending on a per-visit flag
  (`(flag == 0) * 2 + 1`).
- A per-visit rotation: `layer_index % *(int *)(ctx + 0x1e2c)`.
- Feature bits at `call+0xd` gate paths: `0x1`, `0x2`, `0x4`, `0x8`, `0x10`, `0x100`,
  `0x200`, `0x800`.

### Constants, cross-checked against our own model geometry

| constant | value | meaning | matches `h.md` |
| --- | ---: | --- | --- |
| `0x900` | 2304 | hidden dim | yes |
| `0x80` | 128 | head_dim | yes |
| `0x400` | 1024 | sliding-window | yes |
| `0x1200` | 4608 | 2 x hidden, K+V plane stride | — |
| `0x358637bd` | 1e-6f | softmax epsilon | — |
| `0x1ccb000` | 30,191,616 | arena byte offset | — |
| `0x214b000` | 34,910,208 | arena byte offset | — |
| `0xe65800` | 15,093,760 | expert arena offset | — |

Three independent constants agreeing with `h.md`'s geometry (`hidden 2304`,
`head_dim 128`, `SWA 1024`) confirms this sequencer is built for the same model layout
we are porting, so the LDS tile and VGPR budgets below are directly comparable.

## What this survey does NOT establish

- No execution, no profiling. Lane counts, tile depths, occupancy targets and the actual
  launch grid are runtime values. The four counters give exact per-step launch counts
  only when run on real hardware.
- The five `bool` template meanings on `attention_t1/t2` and the exact selection rule for
  `attention8<int N, bool>` remain unresolved; the mode field at `ctx+0x1e40` narrows it
  to three states but not to a kernel name.
- Nothing here proves numerical equivalence with any Loom implementation.
- The REA provider carries two documented Ghidra 12.2 defects (jump tables for
  `clang -O0` switches, and aarch64 byte-offset switches). Neither shape appeared in this
  function, but the capability is not clean for arbitrary targets.

## Next steps that would actually pay off

1. **Instrument our sequencer with Paiton's counter pattern.** Four 64-bit counters
   (primary launches, ops/GDN, MoE, memcpys) exposed through a small getter is a
   few hours of work and gives exact kernels-per-step for Loom without any profiler —
   which matters because `h.md` records that rocprofv3 cannot see Loom's KFD queues and
   occupancy is therefore unknown.
2. Test the gfx1201/gfx1200 finding against our own port: if the device code is identical
   here, `dual_target.py` may be solving a problem that does not exist for this model.
3. Re-read `KERNEL-PORT.md`'s `fragment_memory.payload_layout` failure against the
   observation that these kernels use only 16x16x16 WMMA, wave32, and no LDS staging on
   the KV-write path. That is a materially different design from a `_swa`/`_partial`
   peel-and-tail scheme.
4. Option A in `h.md` proposes a tiled wmma reader at 18,944 B LDS. Paiton's nearest
   equivalents are `attention8<1,false>` at **19,968 B LDS / 193 VGPR** and
   `attention4` at **25,856 B / 250 VGPR**. That is strong evidence Option A's LDS budget
   is realistic on gfx1201.
