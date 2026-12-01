# E5 — are the gfx1200/gfx1201 `_rdna4` twins necessary? (verdict: no)

Experiment for `PAITON-VS-LOOM-ACTIONABLE.md` E5, run 2026-11-26 on [ci-host].
Question: does the same kernel need a separate emission per gfx12 chip (gfx1200 vs gfx1201)?

## What our per-target emission actually is

The twins are a **gfx11↔gfx12 family** split, not a per-chip one:

- `flash2_rdna4.to_rdna4()` (`work/flash2_rdna4.py:30`) rewrites the four flash2 attention
  sources for the RDNA4 WMMA fragment layout: `vector<16xf16>` operands → `vector<8xf16>`
  (`:94-99`), P^T xor-16 shuffles + `vector.interleave` deleted (`:66-71`), row offsets
  `vector.iota %lane_h8_i32 step %r4_c1_i32` (`:68`), rel-bias rebase (`:79-88`), epilogue
  column base (`:103`). The docstring (`:1-6`) states both layouts. This is a **real
  source-level difference**: RDNA3 and RDNA4 WMMA fragments differ.
- `flash2_rdna4.twin_names()` (`:143-145`) adds `target(@rdna4)` + the `_rdna4` suffix,
  same launch signature.
- `dual_target.apply()` (`work/dual_target.py:246`) tags the base K `target(@rdna3)`, the
  twin `target(@rdna4)`; header `amdgpu.target<gfx11-generic> @rdna3` /
  `amdgpu.target<gfx12-generic> @rdna4` (`dual_target.py:54`, family registry
  `loom-kb/device/rdna4/family.json:6` `"gfx_generic": "gfx12-generic"`). Each launch
  becomes a `template.apply` with two providers (`dual_target.py:282-286`) — the providers
  pass **identical** grid/arg operands to K and K_rdna4: no per-target tile constants, no
  per-target launch geometry, no per-target instruction selection. The target attribute is
  a selection gate only.
- Nothing in the tree is per-chip: `grep -rn gfx1200` over `work/ tools/` finds nothing;
  the chip is chosen at compile time by `loom-compile --target=amdgpu:gfx120X` only.

## Compile comparison (hrx_loom 0.3.0, `--format=amdgpu-hsaco`)

Program: `tmp/reproduce/bundle/llm.bundle.loom` (sha256 `8d6a44e7…`, rollback #1).
Same program, same `--root`, `--target` the only variable.

| root kernel | bytes 1200 | bytes 1201 | sha | differing bytes | resources | opcode set | instr stream |
|---|---:|---:|---|---:|---|---|---|
| `@g_ink_attention_flash2_ts2_rdna4` | 33,792 | 33,792 | differ | **2** | identical | 85 = 85 | 0 diff / 5,184 lines |
| `@g_gemm_q8_0_store_rdna4` | 9,200 | 9,200 | differ | **2** | identical | 58 = 58 | 0 diff |
| `@g_moe_ggu_q8_0_fused_k2304_rdna4` | 13,312 | 13,312 | differ | **2** | identical | 64 = 64 | 0 diff |

The 2 differing bytes in every case:

1. ELF header `e_flags` target ID: `0x48` = gfx1200 vs `0x4E` = gfx1201
   (SDK `reference/hrx-system/build_tools/amdgpu/target_map.py:104,110`);
2. the last char of the `amdgcn-amd-amdhsa--gfx120X` triple in the `.note`
   (`amdhsa.target` note).

Resource lines (`llvm-readelf --notes`) identical for all three pairs, e.g. ts2_rdna4:
`vgpr_count 214`, `sgpr_count 72`, `group_segment_fixed_size 18944`, `wavefront_size 32`,
`max_flat_workgroup_size 192`. `llvm-objdump -d` opcode sets and full instruction streams
byte-identical. This is the same shape Paiton's survey item 4 found (".so sha256 differs
only because of embedded identity metadata").

Two further checks:

- Stripping `target(@rdna4)` from the kernel text and recompiling for gfx1201 gives a
  **byte-identical** HSACO (33,792 B, `cmp` clean) → the target attribute changes nothing
  in codegen; it only selects which kernels a target is eligible for.
- `--target=amdgpu:gfx12-generic` also compiles (33,792 B, `e_flags 0x1000059
  generic_v1`); its `.text` section is byte-identical to both exact-target objects —
  the 170 differing bytes are all in header/notes/string-table/section-header metadata.
  So one generic-flagged emission carries the same machine code for both chips.
  (`--target=amdgpu:gfx120X-all` is rejected by loom-compile 0.3.0: "not supported".)

## Verdict

- **No separate twins per gfx12 chip.** One gfx12 emission covers gfx1200 and gfx1201;
  the code objects are identical-but-for-2-bytes-of-identity-metadata.
- **The `_rdna4` twins themselves stay**: the difference the mechanism solves is
  gfx11 vs gfx12, and that one is real — the same kernel's gfx11 base compiled for
  gfx1151 is 46,064 B vs 33,792 B, `vgpr_count 249` vs `214`, with 13 opcodes absent from
  gfx12 (e.g. `s_barrier` vs `s_barrier_signal`/`s_barrier_wait`, `s_waitcnt` vs
  `s_wait_alu`/`s_wait_*cnt`, `global_store_b32` vs `global_store_b128`) and 16 the other
  way. That difference comes from the WMMA source rewrite, not from the target attribute.
- **Work saved in our tree: none to delete** — we generate no per-gfx12-chip variants
  today (the per-target split is at gfx11-generic/gfx12-generic granularity). The
  experiment closes the open question so nobody builds R9700-only vs gfx1200-only twin
  paths; if a single code object must run on both chips, compile once with
  `--target=amdgpu:gfx12-generic` (driver-acceptance of a generic-flagged object on a
  specific chip is a runtime question not tested here — no card was touched).
- No change made to `dual_target.py` / `gen_twins.py` / `flash2_rdna4.py` (deliverable is
  this answer; the orchestrator decides).

Scratch: `[user-home]/e5/` (HSACOs, disassemblies, notes; re-creatable from the
commands above). [ci-host] only, no card, no [gpu-host] writes, no program files modified.
