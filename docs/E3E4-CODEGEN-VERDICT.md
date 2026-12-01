# E3/E4 codegen verdict — closed as compiler questions, not kernel questions

Method: copied the **live** deployed program off [gpu-host] (read-only `scp`, `9bcdfe1861…`, 5,844,674 B, sha verified on
the host), compiled kernels with the pinned 0.3.0 toolchain into `[user-home]/e34/`, and read
`reference/hrx-system` (which is at `54b42d1d`, one commit past the 0.3.0 wheel). Every emission claim was
cross-checked against the shipped `libloomc.so` strings, so the version skew does not change the verdicts.

## E4 — `s_clause` and `v_dual_*`

**`v_dual_*`: already emitted.** `g_ink_attention_flash2_ts2_rdna4` at gfx1201 is 4,808 instructions, of which **146
are `v_dual_*` lines and all 146 are `X :: Y` pairs** (292 VALU ops). `g_gemm_q8_0_store_rdna4` has 5 pairs. The
backend owns this as a real stage: `planning/vopd_plan.h:5-10` ("two VALU packets that remain adjacent … may become
one native dual-issue packet"), called from `planning/packet_plan.c:74`; `libloomc.so` carries 23 `v_dual_*`
mnemonics. The survey's premise ("Neither appears in Loom's kernel") is **already false at
`step24-artifacts/orig.ts2_rdna4.hsaco`: 144 `v_dual_*`**. Nothing to ask for here — only a coverage question (146 of
2,977 VALU ops are paired).

**`s_clause`: absent from the backend, not merely unemitted.** Zero in both kernels. There is no descriptor —
`grep -i clause loom/py/.../descriptors/*.py` returns nothing (the only "clause" in the tree is
`planning/replay_clause.{c,h}`, which is XNACK register retention); `strings libloomc.so | grep -c '^s_clause'` = 0.
The ISA accepts it (`printf 's_clause 0x3\n' | llvm-mc -mcpu=gfx1201` → `[0x03,0x00,0x85,0xbf]`), and the other
engine's `attn__gfx1201.co` has **488** of them with immediates 0x1-0xf.

*The ask, precisely:* a post-planning stage in `loom/src/loom/target/emit/native/amdgpu/` (after wait/DPP planning,
where `delay_alu`/`short_wait` already live) mirroring LLVM's `SIInsertHardClauses` — add an `S_CLAUSE` descriptor
(ENC_SOPK, imm16 = count-1), then group **contiguous** package addresses up to 16 instructions (the observed maximum
immediate is 0xf), never crossing a branch target, an `s_branch`/`s_cbranch`, a wait, or an EXEC write. No change to
`vopd_plan`; clause grouping is fetch-only. Sizing proxy on ts2_rdna4: 1,610 scalar ops in 773 runs, mean run 2.08, 88
runs >= 4, 47 >= 8, max 63, so about 88-135 clause sites. The upside is instruction-fetch bandwidth and is
**unmeasured**.

## E3 — b64 EXEC and `payload_layout`: drop H-A

**Counts confirmed on the live program, not stale:** `s_and_saveexec_b64` 19, `s_and_b64` 163, `s_mov_b64` 64;
metadata `wavefront_size: 32`, `vgpr_count: 214`, `sgpr_count: 72`, `group_segment_fixed_size: 18944` (the survey's
207 VGPR is the stale number). The nuance the survey missed: **0 of the 163 `s_and_b64` touch EXEC** — they are
ordinary SGPR-pair mask ANDs (`s_and_b64 s[8:9], s[8:9], s[14:15]`), and 55 of the 64 `s_mov_b64` are
`s_mov_b64 s[0:1], exec`. The real b64-EXEC population is 19 saveexec plus 55 EXEC reads feeding 64-bit mask
arithmetic.

**Who emits it:** every occurrence is present in the IR immediately after **`source-to-low`** (per-pass counts
163/19/12 at that pass; 52 `mov_b64` materialise later). Emitters: `control_loop_emit.c:1225`, `:1284`, `:1308`
(`S_AND_SAVEEXEC_B64`), `control.c:1069`, and `mask.c:40` (inside `loom_amdgpu_emit_i1_mask_select`, `mask.c:28`). The
width is **not** the wave32 profile: mask values are an i64 SGPR pair (`subgroup_mask.c:19-32`, and the dump shows
`slice %b$121[0] : reg<amdgpu.sgpr x2>`), and the sole saveexec descriptor pins EXEC at `size_bits=64`
(`alu.py:1887`, `descriptor_key="amdgpu.s_and_saveexec_b64"` at `alu.py:1864`). The only wave32-specialised helper is
`emit_lane_mask_low32` (`emit_support.c:429`, used at `:469`), and it serves SCC tests only.

**Falsifier: not run, and not runnable from outside the compiler.** No b32 exec descriptor exists in `loom/py`
(`grep saveexec_b32` → nothing), no attribute or target-profile switch, and the wave32 path never reaches the exec
save/restore. The b32 form *is* used on this silicon by another compiler — `attn__gfx1201.co` has **969
`s_and_saveexec_b32`, 0 b64 saveexec** (and `s_and_b32 exec` x14) — so H-A's premise is a codegen choice rather than a
hardware constraint, and by the survey's own instruction it stays **untested**, not confirmed.

**And the blocker it was invented to explain is gone.** Compiling **all 60 exported kernels** of the live program at
gfx1201 produces **zero** `fragment_memory.payload_layout`. Line 24909 is not a fragment op in either program
(`guarded.loom:24909` is a `vector.store`; `live.loom:24909` is an `index.cmp`). The diagnostic is raised at
`fragment_memory/plan.c:1046` from flags set at `:978-982` (numeric-schema mismatch) and `:1005-1009`
(`!payload_matches`) — layout and type comparisons that never read EXEC. **H-A is dropped**, and any session that
still believes the attention path is blocked on `payload_layout` is working from a stale premise.

## Evidence table

| claim | source | line |
|---|---|---|
| live program hash/size | [gpu-host] `[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom` | — |
| 146 `v_dual_*`, all paired; 4,808 instrs | `[user-home]/e34/ts2_rdna4.dis` | passim |
| 0 `s_clause` in ts2 and gemm | `ts2_rdna4.dis`, `gemm.dis` | — |
| VOPD packetisation exists, called | `planning/vopd_plan.h` / `packet_plan.c` | 5-10 / 74 |
| only saveexec descriptor, EXEC 64-bit | `loom/py/.../descriptors/alu.py` | 1864, 1887 |
| mask width comes from the i64 type | `lower/subgroup_mask.c` | 19-32, 42 |
| saveexec emit sites | `lower/control_loop_emit.c` | 1225, 1284, 1308 |
| mask AND emit site | `lower/mask.c` | 28, 40 |
| b32 mask helper (SCC only) | `lower/emit_support.c` | 429, 469 |
| diagnostic origin and flag sites | `lower/fragment_memory/plan.c` | 1046, 978-982, 1005-1009 |
| other engine: 969 `s_and_saveexec_b32`, 488 `s_clause` | `paiton-kernels/codeobj/attn__gfx1201.co` | — |

## Inferred, not read

- The clause-grouping upside (~88-135 sites) follows from run-length statistics; no win was measured.
- `imm = count-1` with a 16-instruction cap is inferred from the observed immediates topping out at 0xf, not from the
  ISA document.
- The 9 kernels failing at `TARGET/005` / `SUBRANGE/009` are probably never dispatched on gfx1201; untested.

## Unknown, would need

- Whether b32 EXEC clears any diagnostic — needs the compiler change first.
- The decode-side benefit of `s_clause` on gfx1201 — needs a counter run on the emulator or the card.

## Gaps found while looking

- `inkling/AGENTS.md` pinned `472c4e01…`, 5,812,454 B while the live program was `9bcdfe18…`, 5,844,674 B — one
  deployment stale. Fixed.
- `PAITON-KERNEL-SURVEY.md` contains **no** mention of `s_clause` or `v_dual` (0 hits), so E4's claim is uncited there
  — and false for `v_dual`.
- `--dump-ir-output=dir` without a trailing slash writes one 10 MB file, silently.
