# Decode-attention bottleneck: parallelism vs LDS/occupancy vs inner loop

Date: 2026-07-12. Target: R9700 (gfx1201, RDNA4 Navi 48 XTW). Program:
`[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom` (6,029,450 B, hardlinked, read-only).
Local sha-verified copy analyzed: `work/fp8/llm.fp8.loom`.
Artifacts ([gpu-host], `[user-home]/attn-audit/out/`): `*.loom` roots, `*.hsaco`,
`*.report.json` (loom-compile --compile-report=details, gfx1201, all rc=0),
`split_span.asm` (llvm-objdump).

**Verdict up front: none of the three resource limits is the binding one.**
The 17 ms is the *inner loop itself* — specifically its K/V re-read pattern
(12× redundant DRAM streaming vs 377 MB unique) plus a scalar, zero-matrix,
per-key load-wait chain. Parallelism is not exhausted (512 of 768 resident
WG slots used), LDS is zero, and VGPR occupancy (56%/SIMD) is a secondary
+11% lever at most. The kernel edit worth trying is a **KV-once token-tiled
split_span** (wmma QK tile + LDS staging + multi-buffered KV prefetch).

---

## 1. Per-kernel compile report (gfx1201, --compile-report=details)

All three roots compile clean (rc=0). Numbers from `*.report.json`
(`target_resources` + `residency_constraints`), not from hand-waving:

| kernel | WG size | static insns | code bytes | VGPR (final / peak-live) | SGPR | LDS | spills | wmma/mfma | hsaco |
|---|---|---|---|---|---|---|---|---|---|
| `g_ink_attn_split_span` | 96 (3 subgroups) | 1,395 | 7,032 | 148 / 163 | 53 | **0 B** | 0 | **0** | 13,288 B |
| `g_ink_attn_split_swa`  | 96 (3 subgroups) | 276 | 1,444 | 56 / 71 | 34 | **0 B** | 0 | **0** | 9,192 B |
| `g_ink_attn_combine`    | 32 (1 subgroup)  | 393 | 2,172 | 23 / 23 | 22 | **0 B** | 0 | **0** | 9,184 B |

Instruction mix (split_span, static, whole body): vector_alu 444, scalar_alu 329,
register_move 207, control 92, branch 66, global_memory 66 (42 loads, 24 stores),
local_memory **0**, conversion 10, wmma **0**, mfma **0**. (descriptor_count 848
is a bookkeeping counter, not an instruction.)

### Occupancy arithmetic (compiler's own gfx1201 residency model)

Per-SIMD limits as reported in `residency_constraints`:

| resource | pool | granularity | units | rounded | floor(pool/rounded) | limiting |
|---|---|---|---|---|---|---|
| amdgpu.vgpr (split_span) | 1,536 | 24 | 148 | 168 | **9** | **yes** |
| amdgpu.sgpr | 2,048 | 128 | 53 | 128 | 16 | no |
| amdgpu.lds | 131,072 B | 1,024 | 0 | 0 | 16 | no |
| workgroup_slots (fixed) | — | — | — | — | 16 | no |

- Resident subgroups per SIMD = floor(1536 / (148 rounded to 24 → 168)) = **9 of 16 = 56%**.
- The compiler itself says `reduction_units_to_next_better_tier: 4`: dropping
  final VGPR 148 → 144 (rounds to 153… 144→granule 24→144? no: 144/24=6 → 144)
  buys tier 10, i.e. **9 → 10 subgroups/SIMD (+11% overlap)**.
- Per CU (4 SIMDs): 9×4 = 36 subgroups = **12 WGs** of the 3-subgroup shape
  (12×3 = 36 exactly). Per machine (64 CUs): **768 resident WGs**,
  768×96 = **73,728 threads**.
- `split_swa` (56 VGPR → 72): floor(1536/72) = 21 > 16 → capped at 16/16
  (100%, `limiting_resource: max_waves`). `combine` (23 VGPR → 24): 16/16, 100%.

Hardware used for machine-level math (TechPowerUp, R9700 = full Navi 48 XTW):
64 CUs, 4,096 SP, 32 GB GDDR6, 256-bit @ 20 Gbps = **640 GB/s peak**,
boost ≈ 2.9 GHz. L2 8 MB + Infinity Cache (RDNA4) — re-read locality below.

## 2. Is the 512-WG launch saturated, short, or occupancy-limited?

Decode step at 184,000 depth: launch = `workgroups(%spans, 8, %cS)` =
(1, 8, 64) = **512 WGs × 96 threads = 49,152 threads = 1,536 subgroups**.
(Note: the task brief's "256 threads/WG" doesn't match the source —
`workgroup_size(96,1,1)`; the verdict is unchanged either way.)

- Resident capacity: 768 WGs / 73,728 threads / 2,304 subgroups (VGPR-limited).
- Launch fits in **one wave with room to spare**: 512/768 = **66.7%** of WG
  slots; 1,536/2,304 = 66.7% of subgroups; 49,152/73,728 = 66.7% of threads.
  33% of the machine's VGPR file sits idle during the launch.
- ⇒ **Not (a)** saturating, **not (b)** short of parallelism (every WG is
  resident simultaneously; nothing queues), **not (c)** LDS-limited (LDS = 0).
  VGPR limits occupancy to 56%/SIMD but that is a secondary effect: even at
  100% occupancy the launch still occupies only half the thread slots.

If splits went 64 → 128 → 256: launches 1,024 / 2,048 WGs = **1.33 / 2.67
residency waves** (768 resident cap) — i.e. split-count *increases* queuing;
the current 512 is below the cap.

## 3. Where the 17 ms goes inside one workgroup

Per WG (split_span, spans=1, t=16, depth 184,000): 3 waves (one per GQA head
of this KV head group). Each wave runs the %cb token-group loop 4× (16 tokens
/ 4), and each group streams its KV range once: ~4 × 2,890 keys.

**Static per-key instruction cost** (llvm-objdump branch-graph analysis,
all 4 tokens per iteration — the key loop processes 4 tokens' softmaxes per
iteration, so K/V is shared across those 4):

| loop | static instrs/key (4 tokens) | notes |
|---|---|---|
| near key (last ~1,024 keys) | **456** | +16-fmac rel-bias dot, +4× b128 bias loads, per-token val guards |
| far key (the other ~64%) | **229** | 2× global_load_b32 (K,V) + 4 fp8→f32 cvt + 4×(4-fmac dot + DPP reduce + exp + rescale) |

Weighted ≈ **310 instrs/key**. Per wave ≈ 4 × 2,890 × 310 ≈ **3.6M instrs**;
per WG ≈ 10.8M; machine-wide (1,536 waves) ≈ **5.5B instrs**.

Resource comparison per WG:

| resource | per WG | machine (512 WGs) | floor time |
|---|---|---|---|
| LDS | **0 B** | 0 B | 0 |
| ALU | ~10.8M instrs | ~5.5B | **≈ 5–7 ms** at 256 SIMDs × 2.9 GHz × 1.2–1.5 issue |
| DRAM unique | 0.735 MB (1 chunk K+V, fp8 128 B/key × 2 planes) | 377 MB | 0.6 ms @ 640 GB/s |
| DRAM issued | 8.9 MB (4× token-group re-scan × 3× GQA waves) | **4.55 GB** | 7.1 ms @ 640 GB/s peak; ~9–12 ms at realistic 45–65% efficiency |

Why the issued/unique ratio is 12×:
- **4× token-group re-scan**: the 4 %cb iterations (tokens 0-3, 4-7, 8-11,
  12-15) at nearly identical depth re-stream the same 0.735 MB chunk four
  times. The 4 tokens *within* a group share the K/V load (that's the design
  win already in the kernel).
- **3× GQA wave duplication**: 3 waves per WG read the same KV for 3 of the
  24 query heads. Same CU, identical 128 B lines → mostly L1-absorbed if the
  waves stay in lockstep (RDNA4 L1 per CU is tiny, so partial at best).
- 1,536 concurrent waves × 0.735 MB = 1.13 GB of streaming >> L2 (8 MB) and
  Infinity Cache, so the re-reads are not cache-captured: they go to DRAM.

Inner-loop latency structure (asm): each key = 2× `global_load_b32`
(4 B/lane, K then V) → `s_wait_loadcnt` ~10 instrs later → ~150–300 instrs of
scalar math → next key's loads. **No cross-key prefetch, 2 loads in flight
per wave.** exp lowers to 1 `v_exp_f32_e32`; each 4-dim QK dot is 4 fmacs +
a 6-instruction DPP butterfly subgroup reduce (no LDS, no wmma).

The 17 ms ≈ 9–12 ms streaming the 4.55 GB of redundant K/V + ~5 ms of the
scalar ALU chain, imperfectly overlapped, plus exposed per-key load latency.
It is **not** parallelism (33% of slots idle), **not** LDS (0 B), **not**
primarily occupancy (56%/SIMD; the full +11% tier is the ceiling on that lever).

**The kernel edit worth trying, in order of leverage:**

1. **KV-once token-tiling for split_span** (the big one): process the 16
   tokens per KV tile — wmma QK^T over a 16×128 (Q) × 128×32 (K) tile, K/V
   staged in LDS, 2–3 KV tiles in flight. Kills the 4× re-scan (4.55 GB →
   1.13 GB) and most of the 3× GQA duplication (shared staging → ~0.38 GB
   unique), and multi-buffering hides the per-key load latency. This is the
   old `flash2_partial` shape (32-key tiles, LDS, wmma) that the fp8 rewrite
   abandoned in favor of per-lane scalar streaming — which is exactly what
   cost the 12× redundancy and the 0-wmma profile. Expected: 17 ms → ~2–4 ms.
2. **Splits 64 → 128** (cheap experiment): 1,024 WGs = 1.33 waves; halves the
   serial keys/WG (2,875 → 1,438) and gives the second wave more in-flight
   work to hide latency. Scratch cost: 12.19 → 24.37 MiB at t=16 (§4).
   Expect ~1.1–1.4×, not a step change.
3. **VGPR diet 148 → 144** (compiler-suggested, `reduction_units_to_next_better_tier = 4`):
   9 → 10 subgroups/SIMD, +11% overlap. Free if the source allows it.
4. Deeper KV prefetch inside the current scalar design: <1.2×, strictly
   dominated by #1.

Secondary waste worth noting while in there: the near path (last ~1,024 keys,
36% of keys) costs 2×/key (456 vs 229) because of the per-token rel-bias
16-fmac dot + 4 extra b128 bias loads + val guards.

## 4. Split-count=64 coupling in the program

The split count is **not a runtime parameter** — it is baked in at 9 constant
sites, 73 view-shape sites, 11 assume sites, 5 s_eff recomputes, and 2
allocation blocks, across **5 kernels**: `g_ink_attn_split_swa` (L22385),
`g_ink_attn_split` (L23345), `g_ink_attn_combine` (L23566),
`g_ink_attn_split_span` (L23824), `g_ink_attn_split_swa_span` (L24278).

1. `%cS = index.constant 64` — **9 sites**: 22388, 22409 (split_swa
   launch+body), 23373, 23395 (split launch+body), 23583 (combine body),
   23827, 23857 (split_span launch+body), 24281, 24308 (split_swa_span
   launch+body).
2. View shapes (split size in the type): **49 × `view<[%tokens]x24x64xf32>`**
   (pm/pl partials) + **24 × `view<[%tokens]x24x64x32x4xf32>`** (po partials),
   distributed over the 5 kernels.
3. Assumes: `range(…, 0, 63)` on the split id — **6 sites** (22401, 23386,
   23638, 23646, 23841, 24294); `range(…, 1, 64)` on s_eff — **5 sites**
   (22448, 23441, 23630, 23947, 24415). (The file contains ~28 other `0, 63`
   assumes in unrelated 64-wide tables — gemm/moe workitem ids — spot-checked,
   not split-related.)
4. s_eff recompute `min((nk+7)/8, %cS)` — 5 sites (22447, 23440, 23629, 23946,
   24414); combine re-derives it from its own `%cS` (23583/23629).
5. **Scratch allocation** (per token; `t_dec = t` on decode, `1` on prefill):
   `pm = t×6,144 B`, `pl = t×6,144 B`, `po = t×786,432 B` — in **two
   commands**: `@llm_advance` (L52940–52948) and `@llm_verify` (L69216–69224).
6. Launch z-dim `workgroups(…, %cS)` in the 4 split kernels scales the grid
   automatically; combine's grid (tokens, 24, 1) is split-independent but its
   sequential scan length is s_eff ≤ S.

### Scratch cost by split count (from the allocation constants)

Per token = 6,144 + 6,144 + 786,432×(S/64) B:

| splits S | per token | decode t=16 | prefill t=2048 |
|---|---|---|---|
| 64 (current) | 798,720 B (780 KiB) | 12,779,520 B = **12.19 MiB** | **780 KiB** (t_dec=1 dummy) |
| 128 | 1,597,440 B (1.52 MiB) | 25,559,040 B = 24.37 MiB | 1.52 MiB |
| 256 | 3,194,880 B (3.05 MiB) | 51,118,080 B = 48.75 MiB | 3.05 MiB |

Prefill never sizes this for real tokens ("sized for t < 64; 1 token dummy on
prefill" — source comment): prefill uses the flash2 tile list + a separate
**16-split** listed fallback (`g16_ink_attn_split_listed_swa`, its own
`x24x16` views — a different constant, unaffected).

Other S-coupled costs, all negligible: combine scan 0.029 ms @ S=64 →
~0.06/0.12 ms @ S=128/256 (docs: 0.029 ms); swa/span grids double
(8,192 → 16,384 WGs at t=16) while per-WG work halves (16 → 8 keys/WG, since
window 1024 / S).

---

### Method / provenance

- Extraction: kernel roots + minimal stub program linked with `loom-link`
  (rc=0, 31 KB bundle), compiled per-kernel with
  `loom-compile --target gfx1201 --compile-report=details` (all rc=0) on [gpu-host].
- Occupancy: compiler `residency_constraints` rows (pool/granularity/tier
  arithmetic above), cross-checked against R9700 silicon specs.
- Inner-loop costs: llvm-objdump branch graph of `split_span.hsaco`
  (near loop 0x1780–0x203c = 456 instrs; far loop 0x2048–0x24e8 = 229
  instrs; outer per-wave body 1,376).
- 17 ms ground truth: `kernel-autotune/RESULTS.md` §14
  (`g_ink_attn_split_span` 17.0 ms of 17.86 ms decode-attention total, 16
  tokens @ 184,000 depth, 3% bandwidth-bound characterization).
- No package files touched (hardlinks untouched); all artifacts under
  `~/attn-audit/out/` on [gpu-host].
