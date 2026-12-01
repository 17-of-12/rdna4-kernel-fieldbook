# Paiton vs Loom — actionable kernel comparison

Purpose: give the next agent session something to execute, not another survey. Every number
below was measured from files on this box; every command is reproducible.

Companion docs: `PAITON-KERNEL-SURVEY.md` (inventory), `PAITON-STEP-ABI.md` (sequencer).

## Artifact locations

| What | Path |
| --- | --- |
| Paiton libs (gfx1201) | `[user-home]/projects/paiton-kernels/opt/paiton/inkling2/lib/` |
| Paiton AMDGPU code objects | `[user-home]/projects/paiton-kernels/codeobj/*__gfx1201.co` |
| Paiton kernel table (281 rows) | `[user-home]/projects/paiton-kernels/kernels.csv` |
| Loom attention hsacos | `[project-home]/projects/inkling/work/fp8/gate-logs/step24-artifacts/` |
| Loom kernel IR | `[project-home]/projects/inkling/work/kernels/g_ink_attention_flash2_*.loom` |
| Loom l1 disassembly | `[project-home]/projects/inkling/disasm_all.txt` |

Note: `[user-home]/projects/paiton-kernels/` is outside the inkling repo. Copy or symlink
it if the next session works inside the repo.

## Headline: the LDS/VGPR budget is already proven on gfx1201

> **Target audit (read this before quoting any Loom number).** An audit of all 101 `.hsaco`
> in the tree found **83 gfx1201 (e_flags `0x4E`) and 18 gfx1151 (`0x4A`)**. The 18 are
> exactly the non-`_rdna4` files in `work/fp8/gate-logs/step24-artifacts/` — deliberately
> compiled for gfx1151 by `work/fp8/gate_step24.sh:38-49`, not contamination. **All 8
> `_rdna4` files in that directory are genuinely gfx1201.** So quote the `_rdna4` rows
> below; never quote `orig.swa`, `orig.partial_swa`, `orig.sconv1_swa`, `orig.swa_ring`,
> `orig.dsp_*`, `orig.g16_swa` or their `fp8.` twins as RDNA4 evidence. `disasm_all.txt`
> has no matching hsaco on disk, but its encodings (`s_wait_kmcnt`, `s_load_b256`) assemble
> only for gfx12, so the L1 analysis stands.

| kernel | VGPR | SGPR | LDS | private | max_wg | wave | kernarg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Loom** `flash2_ts2_rdna4` | 207 | 72 | 18,944 | 0 | 192 | 32 | 104 |
| **Loom** `flash2_swa_rdna4` | 226 | 73 | 18,944 | 0 | 96 | 32 | 112 |
| **Loom** `flash2_partial_rdna4` | 219 | 82 | 18,944 | 0 | 96 | 32 | 104 |
| **Loom** `flash2_partial_swa_rdna4` | 228 | 65 | 18,944 | 0 | 96 | 32 | 112 |
| **Paiton** `attention8<1,false>` | 193 | 90 | **19,968** | 0 | 192 | 32 | 432 |
| **Paiton** `attention4` | 250 | 103 | 25,856 | 0 | 128 | 32 | 408 |
| **Paiton** `attention_t1<…>` best | 252 | 82 | 32,256 | 0 | 192 | 32 | 552 |
| **Paiton** `attention_t1<…>` worst | 256 | 95 | 44,544 | 88 | 192 | 32 | 552 |
| **Paiton** `attention_t2<…>` | 190-234 | 73-92 | 56,320-60,416 | 0 | 384 | 32 | 552 |

Two conclusions:

1. **Paiton's `attention8<1,false>` sits in the same envelope as Loom's `ts2_rdna4`**
   (193 vs 207 VGPR, 19,968 vs 18,944 B LDS, both wave32, both `max_wg` 192). The
   `fragment_memory.payload_layout` failure at `llm.loom:24909` is therefore **not** a
   resource-budget problem. Do not spend time shrinking the tile to make it fit — a
   working gfx1201 attention kernel exists at essentially this size.

2. **Loom uses one LDS budget for all four families (18,944 B).** Paiton specializes:
   19,968 → 25,856 → 44,544 → 60,416 as the variant gets deeper. Loom's `partial` and
   `partial_swa` are running with the same headroom as `ts2`. That is unexploited capacity
   in exactly the kernels the port needs.

## Instruction delta — `attention8<1,false>` (Paiton) vs `flash2_ts2_rdna4` (Loom)

Loom: 83 distinct opcodes. Paiton: 124 distinct opcodes.

### In Paiton, absent from Loom (the useful list)

| Group | Instructions | Why it matters |
| --- | --- | --- |
| **WMMA dtype** | `v_wmma_f32_16x16x16_bf16`, `v_wmma_f32_16x16x16_fp8_fp8` | see the dtype regimes below; Loom's `ts2` only emits `…_f16` |
| **RDNA dual-issue VALU** | `v_dual_cndmask_b32`, `v_dual_fmac_f32`, `v_dual_mov_b32` | gfx11+ can co-issue two VALU ops |
| **3-input RDNA ops** | `v_add3_u32`, `v_or3_b32`, `v_max3_num_f32` | one instruction instead of two |
| **Instruction clause** | `s_clause` | groups up to 4 instructions for fetch |
| **32-bit EEXEC idioms** | `v_cmpx_*_e32`, `s_and_saveexec_b32`, `s_cbranch_execnz/execz` | the wave32-native masking form |
| **Barrier** | `s_sendmsg` | LDS barrier without full `s_barrier` |
| **LDS 32-bit** | `ds_load_b32`, `ds_store_b32`, `ds_bpermute_b32` | 32-bit LDS path where Loom uses `ds_store_b16` |
| **Wide scalar load** | `s_load_b512`, `s_load_b96` | fewer scalar load instructions |
| **Cache control** | `global_inv` | explicit invalidate |
| Misc | `v_log_f32_e32`, `v_lshlrev_b64_e32`, `s_cvt_f32_u32`, `s_mul_f32` | |

Note: `v_cvt_pk_f32_fp8_e32` appears in this diff only because it is absent from `ts2`.
**Loom's production decode kernel (`l1`) already uses it** — see the correction under E1.

## Attention dtype regimes — the regime scheme is the real finding

The 35 attention kernels are not one family with flags. They fall into three dtype
regimes, and the regime, not the tile size, is what separates them:

| kernel | max_wg | LDS | bf16 WMMA | fp8 WMMA | iu8 WMMA | regime |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `attention8<1,false>` | 192 | 19,968 | 4 | **64** | 0 | **fp8-native, decode-shaped** |
| `attention8<1,true>` | 192 | 50,688 | 4 | **64** | 0 | fp8-native, wider tile |
| `attention8<2,false>` | 384 | 39,936 | 4 | **96** | 0 | fp8-native, batched |
| `attention4` | 128 | 25,856 | 24 | 0 | **64** | int8 WMMA |
| `attention_t1<…>` | 192 | 32,256-44,544 | **36** | 0 | 0 | pure bf16 |
| `attention_t2<…>` | 384 | 56,320-60,416 | **36** | 0 | 0 | pure bf16, deeper tile |

The `attention8` family is almost entirely fp8 WMMA (4 bf16 against 64-96 fp8), at
19,968 B LDS and 192 threads — **the same envelope as `ts2_rdna4` (18,944 B, 192)**. That
is the single most useful thing in the image for us: an fp8-native matrix-core attention
kernel is proven to fit our exact tile and wave size on gfx1201.

`attention_t1`/`t2` being pure bf16 means Paiton does **not** run fp8 WMMA at long
context; it dequantises there. So the fp8 regime is the short/decode path, which is
precisely where our decode cost sits.


### In Loom, absent from Paiton (what we can drop)

`v_readlane_b32`, `v_cvt_f16_f32_e32`, `ds_swizzle_b32`, `v_swap_b32`, `v_mad_u32_u24`,
`s_mov_b64`, `s_and_b64`, `s_and_saveexec_b64`, `s_or_b64`, `s_xor_b64`, `s_add_co_u32`,
`s_and_not1_b64`, `s_cbranch_execnz` counterpart use of vcc, `s_load_b256`,
`s_wait_storecnt`, `v_lshl_add_u32`, `v_dual_max_num_f32`.

**Interpretation, with a caveat.** Loom's kernel manipulates 64-bit EXEC
(`s_and_saveexec_b64`, `s_mov_b64`, `s_and_b64`) while its own metadata declares
`wavefront_size = 32`, and Paiton uses the 32-bit forms throughout. This is a genuine idiom
difference and worth investigating, but I have **not** established it as the cause of the
`payload_layout` diagnostic — that would be speculation. Treat it as hypothesis H-A below.

Both kernels do declare `wavefront_size: 32`; Loom's gfx11 base and gfx1201 twin have the
same LDS and wave size, so the twin is a codegen change, not a geometry change.

## Concrete experiments, in priority order

### E1 — use matrix cores in decode attention (highest expected value)

**Corrected finding.** An earlier draft of this doc, following `h.md`'s prose, said our
decode kernel dequantises fp8→f16 then does a 4-fmac dot. The actual ISA of `l1`
(`g_ink_attn_split_span_l1`, `disasm_all.txt`) is better than that and worse in a different
way:

| | Loom `l1` (production decode) |
| --- | ---: |
| `v_cvt_pk_f32_fp8_e32` (native fp8 unpack) | 32 |
| `v_fmac_f32_e32` | 56 |
| `v_fma_f32` | 32 |
| `v_add_f32_dpp` (cross-lane reduce) | 32 |
| **`v_wmma`** | **0** |
| **`v_mfma`** | **0** |

So the fp8 conversion is already native — the round-trip worry was wrong. The real gap is
that **the Q·K and P·V dots use scalar VALU FMA only; there is not one matrix instruction
in the production decode kernel.** 88 FMA instructions per inner step where Paiton issues
64-96 fp8 WMMA.

- **Change:** add the fp8 WMMA path to the decode attention, modelled on `attention8<1,false>`
  (19,968 B LDS, 192 threads, 64 fp8 WMMA, 4 bf16 WMMA for the residual), *not* on
  `attention_t1` (pure bf16, 44 KB LDS).
- **Acceptance:** KL vs f16 KV ≤ 0.0035 nats on the existing 184K-token gate (current fp8
  fork is 0.00304); top-1 agreement ≥ 99.5 % (current 99.72 %); decode tok/s at 184K depth
  improves with the load path unchanged.
- **Why this is the right target:** `h.md` measured variant D (synthetic K/V, no arena
  reads) at -66.4 %, i.e. the load path dominates and a pure load optimisation should have
  already paid. It did not. Matrix cores are the one dimension that experiment did not
  touch.
- **Risk:** fp8 WMMA changes accumulation order; the KL gate is the arbiter. Paiton builds
  with `-ffp-contract=off`; keep contraction off so the gate stays comparable.

### E2 — collapse the four attention families to two plus a runtime bounds table

**This replaces an earlier E2 that was wrong.** I previously wrote "Paiton scales LDS to
60 KB, so give our `partial` families a deeper key tile". Two independent checks killed it:

1. **Paiton does not stage the KV tile in LDS at all in its fp8 kernel.**
   `attention8<1,false>` holds 19,968 B of per-wave scratch (3,328 B × 6 waves):
   R0 = accumulator/bf16 transpose (12,288), R1 = **P transpose** (6,144),
   R2/R3 = row max and row sum reduction slots (768 + 768). The KV operands arrive by
   `global_load_b64`/`global_load_b128` straight into WMMA A-side VGPRs. Only the B side
   touches LDS, and what it carries is the quantised softmax matrix P, written by
   `ds_store_b128` and read back by `ds_load_b128` → `v_cndmask` → `v_wmma`.
2. **Its bf16 kernel does the opposite.** `attention_t1<1,1,0,1,0>` (44,544 B) stages tiles
   in LDS and feeds them to WMMA **A** operands directly (`ds_load_b128` → `v_wmma`,
   42 `ds_load_b128` against 4 in the fp8 kernel).

So Paiton ships two genuinely different attention designs: an fp8 one that keeps KV in
registers/global and transposes only P, and a bf16 one that stages tiles in LDS. Neither
supports "deepen the KV tile" as a lesson.

**The real, verified opportunity is different.** Paiton has **no sliding-window kernel
family.** The window is a runtime per-workgroup `(lo, hi)` `int32` pair read as a `b64`
from an `int const*` kernarg table at offset 104 (`attention_t1`/`t2`), 88 (`attention8`),
72 (`attention4`), indexed by `workgroup_id_y` × 4. `window` live in the plugin's layer
descriptor at `+24` and is `0` for full layers (`amd/native_attention.py:150`). Full passes
`[0, T)`, sliding passes `[T-1024, T)`, **same kernels**. The `min(x, 0x401)` clamp that a
previous pass mistook for a window is the relative-position table bound —
`PaitonInkling2AttnRelTableBytes()` returns `0x8040` = 1024 × 32 + 64, matching
`rel_proj bf16 (16, 1024)`.

- **Change:** fold `_swa` into `_ts2` and `_partial_swa` into `_partial`, passing the key
  range as a per-workgroup `(lo,hi)` argument instead of a compile-time family.
- **Acceptance:** identical KL and identical greedy output on the existing gates for all 48
  layer evaluations; the four families become two; `work/kernels/` drops from 8 files to 4
  plus twins.
- **Cost:** this is a dispatch/ABI change, not a kernel rewrite — the window arithmetic
  already exists in the kernels (`h.md:101-115` records the ring buffer and 1024 window).
- **Risk:** our SWA path uses a ring buffer (`%swa_off`, `%swa_cur`) with different
  addressing; merging may be more than an argument change. Check that first.
- **Do not** chase 256 VGPR. Paiton's highest-VGPR t1 variants spill (private segment 12-88 B)
  while ours are at 0. 193-228 is the sane band.

### E3 — test hypothesis H-A: 64-bit EXEC idioms in a wave32 kernel

Loom emits `s_and_saveexec_b64` (19 uses), `s_and_b64` (163), `s_mov_b64` (64) in a kernel
whose metadata says `wavefront_size: 32`.

- **Change:** find what in `flash2_rdna4.py` / the `_rdna4` twin emit path preserves b64
  EXEC forms, and emit the b32 equivalents.
- **Acceptance:** `llvm-objdump -d` on the rebuilt `ts2_rdna4.hsaco` shows zero
  `s_and_saveexec_b64` / `s_and_b64`; KL unchanged; if the `payload_layout` diagnostic
  disappears, H-A is confirmed.
- **Honest framing:** this is a hypothesis. If it does not move the diagnostic, say so and
  drop it — do not keep tuning around it.

### E4 — `s_clause` and dual-issue VALU

Paiton emits `s_clause` and `v_dual_*`. Neither appears in Loom's kernel. `s_clause` groups
consecutive instructions into one fetch; dual-issue lets two VALU ops share a cycle.

- **Change:** check whether Loom's codegen can emit `s_clause` at all. If it cannot, this is
  a compiler-side ask, not a kernel-source change — record it and move on.
- **Acceptance:** either the instruction appears and there is a measured decode win, or it
  is closed as out of scope with the reason written down.

### E5 — confirm the gfx1200/gfx1201 twin question (cheap, do first)

Verified in `PAITON-KERNEL-SURVEY.md` item 4: across attn (35/35), moe (131/131) and ops
(69/69) the device code is **opcode-identical** for gfx1201 and gfx1200.

- **Change:** check `work/dual_target.py` and `work/gen_twins.py` against this. If RDNA4
  twins are being generated per-target with target-specific assumptions, they may be
  solving a problem that does not exist.
- **Acceptance:** a written answer — do we need separate `_rdna4` twins for gfx1200, or does
  one emission cover both? Cite the comparison.
- This is the cheapest item and it may invalidate work in progress, so do it before E1-E4.

## Reproduce any of the above

```bash
# Paiton kernel table
python3 -c "import json;print(len(json.load(open('/tmp/kernels.json'))))"   # regenerate via /tmp/kern.py

# resource line for one kernel
llvm-readelf --notes [user-home]/projects/paiton-kernels/codeobj/attn__gfx1201.co | \
  grep -E "\.name:|vgpr_count|sgpr_count|group_segment|wavefront_size|max_flat_workgroup"

# Loom side
llvm-readelf --notes work/fp8/gate-logs/step24-artifacts/orig.ts2_rdna4.hsaco | \
  grep -E "\.name:|vgpr_count|group_segment|wavefront_size|max_flat_workgroup"

# opcode delta
llvm-objdump -d --triple=amdgcn --mcpu=gfx1201 work/fp8/gate-logs/step24-artifacts/orig.ts2_rdna4.hsaco \
  | awk '/^\t/{print $1}' | sort -u > /tmp/loom.ops
```

## What to tell the next session in one paragraph

Paiton proves fp8-native WMMA attention fits a 19,968 B LDS / 192-thread / 193-207 VGPR /
wave32 kernel on gfx1201 — the same envelope as our `ts2_rdna4` (18,944 B / 207 VGPR) — so
the `payload_layout` failure is codegen, not budget. The concrete gap it exposes is that our
production decode kernel (`l1`) contains **zero matrix instructions**: it does the Q·K and
P·V dots with 88 scalar VALU FMA per step, with native fp8 unpack already in place. Paiton's
decode-shaped `attention8` kernels issue 64-96 `v_wmma_f32_16x16x16_fp8_fp8` at our tile
size. Second, smaller win: we spend 18,944 B LDS on all four families where Paiton scales to
60 KB by variant. Before any of that, close the one open structural question: are the
`_rdna4` gfx1200/gfx1201 twins even necessary.

## Caveats

- No Paiton code was executed. All claims are static (metadata, disassembly, decompilation).
- **Toolchain skew.** Our `llvm-objdump` is LLVM **21.1.8**; the objects were linked by
  **AMD LLD 24.0.0** (`.comment` in each `.co`). Consequently 5.7 % of `attn` instructions
  and 5.76 % of `moe` print as `.long`. Those are mostly VOP3a (`0xD4-0xD7`, opcode in
  bits [25:16]) whose opcodes LLVM 21 lacks, plus unattached 32-bit literals. The earlier
  "`0xd7` = VOPD" reading was wrong: VOPD is `0xC8-0xCB` and LLVM 21 decodes it fine.
  **Matrix conclusions are unaffected** — all gfx12 matrix ops are VOP3P (`0xCC41`/`0xCC46`),
  they all decode, and VOPD cannot encode a matrix op. Instruction-mix ratios are softer
  than quoted. `apt install llvm-22` is the cheap improvement; a ROCm-24 toolchain is the
  exact one.
- Opcode-set differences are only suggestive: the two kernels implement different tile
  shapes with different argument strategies (Paiton kernarg 408-552 B vs Loom 104-112 B), so
  some delta is design, not technique.
- Loom resource numbers above come from `step24-artifacts`, which predates the current
  `work/` tree **and** mixes two targets. Re-read from a fresh gfx1201 build before using
  them as a baseline.
- `kernels.csv` is not a 1:1 map to one library: `attention_t1<true,false,true,…>` appears
  at LDS 32,256 in attn and 34,816 in dflash2. Always filter on the `library` column.
- Ghidra output underpinning the sequencer map is decompiler pseudocode, not source.
