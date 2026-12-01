# PROFILE-STATIC.md — what the compiler says about every kernel we ship

Method: `loom-link` the 17 `_rdna4` roots and the 17 base roots out of the served program
(`program/llm.loom`, sha `10d92c99e9241270`) into two bundles, then `loom-compile` each root with
`--compile-report=details` for its proper target. No GPU time, no contention, fully reproducible with
`bin/audit-static.py`. Raw: `tmp/c1/` (`audit.jsonl`, per-root `report.json`, `summary.txt`,
`suggestions.txt`).

## 1. Headline: the port and the package both use the right matrix hardware

| question | answer | evidence |
|---|---|---|
| Did the converted attention twins fall back to scalar math? | **No** | `math_legalization.scalarized_op_count = 0` on all 34 roots |
| Do the gfx1201 kernels issue gfx12 matrix instructions? | **Yes, WMMA** | `wmma_count` 8-80 per kernel, `mfma_count = 0`, `dot_count = 0` everywhere |
| Any register spills anywhere? | **None** | `allocation_spill_count = 0`, spill storage 0 B, on all 34 |

`mfma = 0` is correct, not a defect: MFMA is CDNA. RDNA3 and RDNA4 both use WMMA, so the handoff's H5
("MoE wave32 WMMA") is **already satisfied** — the GEMM and MoE twins emit 8/16/32/64 `wmma` per
kernel by tile size. There is no scalarised matrix path to fix.

## 2. The actual limiter is LDS (shared memory), not instructions

Occupancy is LDS-bound on 30 of 34 roots. This is the finding that should drive kernel work.

| root | occ % | limiter | LDS B | VGPR | instr | tier |
|---|---:|---|---:|---:|---:|---:|
| `g_gemm_f32_store_m256_rdna4` | **25** | lds | 55,328 | 224 | 1,350 | 4 |
| `g_gemm_q8_0_store_m256_rdna4` | **25** | lds | 55,328 | 232 | 1,305 | 4 |
| `g_gemm_q8_0_swiglu_m256_rdna4` | **25** | lds | 55,328 | 232 | 1,457 | 4 |
| `g_gemm_f32_store_m128_rdna4` | 37 | lds | 36,896 | 192 | 897 | 6 |
| `g_gemm_q8_0_store_m128_rdna4` | 37 | lds | 36,896 | 164 | 843 | 6 |
| `g_gemm_q8_0_swiglu_m128_rdna4` | 37 | lds | 36,896 | 168 | 925 | 6 |
| `g_gemm_q8_0_swiglu_rdna4` | 50 | lds | 27,680 | 88 | 577 | 8 |
| `g_moe_ggu_*_k2304_rdna4` | 50 | lds | 27,648 | 104-108 | 958-1,040 | 8 |
| `g_gemm_*_store_rdna4` | 75 | lds | 18,464 | 64-68 | 366-375 | 12 |
| `g_moe_gdn_*_k1152_rdna4` | **87** | lds | 18,432 | 80-84 | 354-388 | 14 |
| `g_ink_attention_flash2_{swa,partial,partial_swa}_rdna4` | 31 | lds | 18,944 | 219-228 | 6,907-7,175 | 5 |
| `g_ink_attention_flash2_ts2_rdna4` | **43** | **vgpr** | 18,944 | 207 | 4,627 | 7 |

Read across: LDS per workgroup is what pins occupancy. The `m256` GEMM variants stage 55 KB and run at
25 % occupancy — four resident subgroups per SIMD where the GDN kernels get fourteen. Whether that
matters at batch 1-2 (the real workload) is a *dynamic* question, and per `TOOLCHAIN.md` we cannot
answer it without authored benchmarks (C2), because there is no profiler.

## 3. The port itself is an improvement, not just a compatibility shim

| kernel | gfx1151 base instr | gfx1201 twin instr | delta | base occ | twin occ |
|---|---:|---:|---:|---:|---:|
| `flash2_ts2` | 5,697 | **4,627** | **-18.8 %** | 31 % | **43 %** |
| `flash2_partial` | 7,505 | 6,907 | -8.0 % | 31 % | 31 % |
| `flash2_swa` | 7,815 | 6,959 | -11.0 % | 31 % | 31 % |
| `flash2_partial_swa` | 7,825 | 7,175 | -8.3 % | 31 % | 31 % |

Same WMMA counts (48 / 80) on both sides, same 18,944 B LDS, fewer emitted instructions and, for
`ts2`, 12 occupancy points better. The three LDS-limited ones are the candidates for C6.3.

## 4. Where the remaining headroom is, ranked and quantified

1. **`flash2_ts2` is 15 VGPRs from the next occupancy tier** (207 -> 192 would take it from 7 to 8
   resident subgroups). That is the single cheapest, most precisely specified kernel-level target on
   the box, and the compiler states it itself.
2. **`flash2_{swa,partial,partial_swa}` are LDS-bound at 18,944 B / 31 %.** Halving KV staging to
   ~9.5 KB would double resident subgroups. That is a tiling change, so it needs C2's oracle and
   benchmark before it can be trusted.
3. **`m256` GEMM variants at 25 %** are the worst in the box, but they are prefill-shaped (`m256` =
   256-row tile). If prefill is the dominant cost for long-context agents, this is where a tile
   variant could matter; if decode at batch 2 dominates, `_store` and `_gdn` (75-87 %) are far
   healthier and there is little to win.
4. Nothing here says the kernels are *slow*. Occupancy at batch 1-2 is routinely limited by having no
   work to overlap. The honest statement is: **we have a ranked list of static targets, and no dynamic
   evidence yet** — which is exactly what C2 exists to produce.

## 5. What this rules out

- No scalarised math to rescue (H5 closed).
- No spills to fix.
- No missing WMMA on gfx1201.
- No `--config` sweep to run: the report's own config identity is a single materialised
  `__loom_target_context_0_0` bundle; there are no per-instance schedule parameters left to bind.

So the kernel programme is now: author the instrument (C2), rank by measured GPU time (C2/C4), then
make exactly two kinds of change — VGPR dieting on `ts2` and LDS reduction on the LDS-bound attention
kernels — each behind the numerical oracle in C3.
