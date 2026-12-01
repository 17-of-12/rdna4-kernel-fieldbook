# 33 — Is `g_ink_attn_split_span_l1` VA-dependent?

**Verdict: no. The address path is full 64-bit with carry in both specializations; production is not at risk from
buffer placement. The instrument's fault is a bench-harness arena mapping/base mismatch, not a kernel width bug.**

## 1. The address-path diff

Artifacts: bench = `/tmp/span_l1_raw.diff` `-` side (746 instructions / 4,356 B `.text`); service = `+` side
(812 / 4,660 B). Both disassemble cleanly under `llvm-objdump --mcpu=gfx1201`.

**The four folded bases.** Both variants add a 32-bit folded immediate to the 64-bit runtime pair at
kernarg[0x40:0x48] (loaded by `s_load_b256 s[16:23]/s[24:31], s[0:1], 0x38`), with carry:

- bench (0x1388-0x1398): `s_mov_b32 s29, 0x4000000` / `s_add_co_u32 s29, s18, s29` /
  `s_add_co_ci_u32 s31, s19, 0` -> `(s31:s29) = (s19:s18) + 0x04000000`
- service (0x13BC-0x13CC): `s_mov_b32 s23, 0x70000000` / `s_add_co_u32 s23, s26, s23` /
  `s_add_co_ci_u32 s32, s27, 0` -> `(s32:s23) = (s27:s26) + 0x70000000`

Identical shape: unsigned add with carry into the high word. The second hunk (eq path, bench 0x171C-0x1780 /
service 0x1788-0x17EC) repeats it for the other three bases (bench `0x4000400/0x4000800/0x4000c00`, service
`0x70000400/0x70000800/0x70000c00`).

**The K/V arena path (the faulting accesses).** Instruction-identical modulo renaming and `s_wait_alu` placement:
`s_mul_i32 s27, s25, 0x3000` + `s_mul_i32 s28, s3, 0x600` -> `s_add_co_u32 s12, s12, s27` /
`s_add_co_ci_u32 s13, s13, 0` (bench 0x10D8-0x10F4 = service 0x10E4-0x1104); V base = `s14:s15 + (s3*0xc0 + s25*0x600)`
with carry, then `global_load_b128` at `s[12:13]`. The K/V bases are full 64-bit runtime kernarg values (0x28, 0x30);
the 64 MiB plane stride lives in the runtime args, never in the immediates. The map indirection
(`s_mul_i32`+`s_mul_hi_u32` for row*40, the i64 `map64` load, page*4 shift-decomposed) is also identical.

**Where the difference enters.** Three places, all benign:

1. *Constants*: the folded low-32-bit bases (`0x04000xxx` bench vs `0x70000xxx` service - per-process placement).
2. *High-half materialization*: the service inserts two `v_cndmask_b32_e32 v0, v7, 0xE0000000, vcc_lo` plus 4-byte
   `v_lshl_or_b32` forms into the scalar-load carry chain; the bench has plain `v_lshlrev v39, 10, v7` /
   `v_lshrrev v7, 22, v7`. Cause: the bench's high half is 0 and the select folds away.
3. *One non-renaming instruction*: the scalar chain's low term is `v_mov v7, s30` (bench, `s26&15`) against
   `v_mov v7, s5` (service, kernarg[0x10]), at three sites. Outside the faulting b128 path; value-equivalence is not
   statically decidable from the disassembly and is the one item worth a hardware check.

## 2. Equivalence verdict

**Behaviourally equivalent address arithmetic.** No signed shift in either object (zero `s_ashr`/`v_ashr`); the signed
compares sit only on loop counters and guards, never on address words; the only 32-bit-truncating operations are
`s_mul_i32` on offset terms with the same constants and operands in both variants, placement-independent and bounded
by the IR's index assumes (`physical < 2^27`, `pool < 2^31`, `plane <= 14`).

## 3. Correct address range, and production

The instruction sequence imposes **no VA restriction**: `addr = (u64)kernarg64[0x40] + imm32`, and the K/V bases at
kernarg[0x28]/[0x30] are carry-propagated 64-bit adds - correct across the whole 64-bit space for any placement,
*provided the code object was compiled for that placement* (the fold invariant). The deployed package is
self-consistent: folded bases `0xE0000000_70000000` with upper 0xE0000000; pool 28 GiB elastic; arena 9,286,844,416 B;
K/V planes `pool*1024` apart.

**Production risk: not at risk.** The faulting addresses are high VAs exactly 64 MiB apart - the 64-bit arithmetic
executed *correctly* at high VAs, where a truncated path would have faulted low. The faulting accesses are the b128 K/V
reads, whose code is instruction-identical in both variants and whose bases are pure runtime values: the bench's arena
mapping does not cover the addresses the kernel legitimately computed. Residual item only: the fold invariant means a
stale code object after an allocation move would fault, and the service recompiles per placement, so that would be a
runtime cache bug rather than a kernel bug.

## 4. Cheap falsifier

**Instrument-side high-VA placement (cheapest).** Place the case buffers at `0xE0000000_70000000` (harness change or
placement override) and run. Expected if production is not at risk: the instrument compiles the ~812-instruction shape
and the case runs clean, closing both the fold question and the `s26&15` item. If it faults at high-VA placement, the
address construction itself is broken and production is one allocation change from faulting. Harness action
regardless: diff the case's declared arena base against the mapped base and the mapping's coverage.

## Provenance

Analysed by a read-only investigator from artifacts: `tools/c2/results-fulladv-t4-20261127/CODEID.md`, the raw
disassembly diff, the kernel IR in `fulladv.module.loom`, [gpu-host] dmesg fault records, and the deployment's allocation
sizes. No card run, no service interaction, no rebuild.

Residual unknowns: the 4-byte `v_lshl_or_b32` encodings were not decodable by LLVM 21 and their operand semantics are
inferred from position and context (the same words appear identically in both variants, so the verdict is unaffected);
and the scalar-chain term source difference is the one item the falsifier is designed to settle.
