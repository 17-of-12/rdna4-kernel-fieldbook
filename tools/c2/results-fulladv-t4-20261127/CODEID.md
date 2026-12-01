# CODEID — does the measurement instrument compile different code than the service runs?

Question #1 from the fulladv t=4 campaign. Answer: **yes** — for 2 of the 4 targeted
kernels, including the faulting one. Not a compiler/version mismatch: same libloomc,
same target, same pipeline; the difference is **per-process constant folding** of
runtime buffer addresses into the machine code.

Date: 2026-11-27. Method and evidence below. All raw artifacts under
`[user-home]/pipeline/codeid/` (loomc/ = standalone, bench/ + benchreq/ = benchmark
path, svc/small/ = live service).

## Setup verified

- Host: [gpu-host] (192.168.4.15). It carries **two Radeon AI PRO R9700 (gfx1201, 32 GB)**
  plus a Strix Halo iGPU (display only). Both `loom-serve` instances bind to R9700 UUIDs
  (`amdgpu://GPU-4797…` :8081, `amdgpu://GPU-df29…` :8402) — **same target as the
  fulladv runs** (`--target=amdgpu:gfx1201`). No target mismatch.
- Service code objects: extracted from live `loom-serve` process memory (ELF objects in
  the compiled-code cache pool; one small object per kernel, 9–13 KB). 66 objects
  captured across two snapshots; every object's RX `PT_LOAD` segment cross-checked
  against its `.text` section header where the section table was intact; duplicate
  snapshots agree byte-for-byte, so the extractions are stable, not torn.
- Bench code: `loom-benchmark --compile-only` on `fulladv.module.loom` captures the
  exact per-case compile request (`capture0000-r0000.loombc`, `compile_state:
  succeeded`); recompiling that request with `loom-compile --target=amdgpu:gfx1201
  --format=amdgpu-hsaco` is deterministic (proven below), so the result **is** the code
  the instrument runs.

## Findings

1. **Same compiler, deterministic.** For `g_head_mv_t4_q8` and
   `g_moe_gu_q8_0_fused_q8_k2304_r4`, the bench-compiled HSACO and a live-service code
   object are **byte-identical** (full object sha256 equal: `b1ef2262…`, `0adfc095…`).
   There is no separate "service pipeline" vs "strict pipeline" at the level of passes
   or versions — both processes run the same libloomc default pipeline for gfx1201.

2. **But the code is specialized per process.** Every captured kernel folds **four
   buffer-base addresses** into immediates (slots at 4 KiB stride). In the service
   objects the folded lower-32-bit bases are `0x70000000/0x70000400/0x70000800/
   0x70000c00` (full VA `0xE0000000_70000xxx`); in the bench compilation they are
   `0x04000000/…/0x04000c00` — the bench's own case-buffer placements, sub-4 GiB.
   The final address is a 64-bit add of the folded immediate and a runtime argument,
   so both variants are internally consistent; they just reference different memory.

3. **The folding changes the machine code.** For `g_ink_attn_split_span_l1` (the
   faulting kernel): bench variant **746 instructions / 4,356 B**, service variant
   **812 instructions / 4,660 B**. Normalizing folded immediates and register names,
   sequence similarity is 0.807 — the divergence is register allocation, scheduling
   (`s_wait_alu` placement), and local instruction-selection changes (e.g. bench
   `v_lshl_add_u32 v8, v1, 5, v0` + separate `s_lshl_b32`+`s_mul_i32` sequence vs
   service `v_lshlrev_b32_e32` with the shift folded into the multiply).
   `g_ink_attn_split_swa_span`: bench 984/5,468 B vs service copies 966–…/5,376–5,476 B
   (six distinct service versions), similarity 0.692. No service swa_span copy matches
   the bench variant byte-for-byte.

4. **Specialization is per request, not per process.** The live service held 44
   `head_mv` objects with **23 distinct .text versions** (2,604–3,796 B), 9 `moe_gu`
   (6 versions), 11 `swa_span` (6 versions), 2 `span_l1` (1 version). Different requests
   (different buffer placements/constant values) compile different code; identical
   constants compile identical code (both copies of each version are byte-equal).

## Implication for the span_l1 page fault

The instrument has **never executed the code the service runs**. The faulting kernel is
exactly in the class where the two pipelines' outputs diverge. The earlier "prime
suspect" phrasing (service vs strict pipeline codegen difference) is refined to:

- one pipeline, two specializations; the **bench's 746-instruction variant is unique to
  the instrument** and has no production counterpart;
- a bug specific to that variant's schedule/allocation (e.g. in the 64-bit address
  construction for the 9.28 GiB arena, whose K/V reads are the faulting accesses, one
  plane stride apart) would fault in the instrument and never in the service — matching
  the observation (service runs the same kernel shape in production without faulting);
- conversely, a service-variant-only bug would never appear in the instrument. Either
  direction is now on the table; "same source, same args, only the fixture differs"
  bisection (NOTES.md) cannot distinguish them, since both variants were compiled with
  the bench's folded constants in every run.

The access-sanitizer is unavailable on this device, so the discriminator is to make the
instrument compile and run the **service's specialization**: the bench request mechanism
folds whatever buffer placements the case materializes; forcing the case buffers into
the service's VA layout (or comparing the two disassemblies line-by-line at the arena
address arithmetic) is the next step. Disassemblies:
`/tmp/span_l1_raw.diff` (service vs bench, instruction-level) and the per-object
disassemblies in `[user-home]/pipeline/codeid/svc/small/tx/*.s`.

## Reproduction

```
# bench-path code (deterministic):
loom-compile benchreq/g_ink_attn_split_span_l1.loombc \
  --target=amdgpu:gfx1201 --format=amdgpu-hsaco --output=out.hsaco
#   -> 13,296 B object, 4,356 B .text (746 insns)

# service objects: live-memory extraction (two snapshots, union, RX PT_LOAD segment):
#   [user-home]/pipeline/codeid/svc/small/obj_snap1_*.bin
#   span_l1 = obj_snap1_0d4fd1f49d52ae2a.bin (and 3a05bcb7…, identical .text)
#   .text = 4,660 B (812 insns), folded bases 0x70000xxx / upper 0xE0000000
```

Caveats:
- Service snapshot predates the 13:33:13 service restart; the compiler is
  deterministic, so the new process recompiles identical objects for identical
  requests.
- The five service objects with torn section tables (no `.rodata`/`.text` section
  entries) still yield trustworthy code because their RX `PT_LOAD` extraction matches a
  valid snapshot twin byte-for-byte.
