# gfx1201 Flash-Attention twin port — evidence and plan

Goal: make `loom-fun/unsloth-Inkling-2-Mini-loom` JIT and run on a Radeon AI PRO R9700 (gfx1201)
without disturbing the working gfx1151 (Radeon 8060S) deployment.

## Evidence (measured 2026-11-21)

| fact | how |
|---|---|
| Package has 53 `_rdna4` twins (MoE/GEMM), **zero** for `g_ink_attention_flash2_*` | `grep` on `program/llm.loom` (5,539,325 B) |
| Four attention families: `_ts2` (16 launches), `_partial` (16), `_swa` (80), `_partial_swa` (80); all pure gfx11 (`vector<16xf16>` 325-355, `vector<8xf16>` 0) | extracted kernel bodies |
| gfx1201 serve fails with `AMDGPU/023 ... fragment_memory.payload_layout` at `llm.loom:24909`, 4,560 diagnostics | `loom-serve --device=amdgpu://GPU-df296ae94fa9916a`, then one chat request |
| Same failure with hrx-loom 0.2.0 **and** 0.3.0 | two venvs, same deployment |
| gfx1151 runs the same package: 41 tok/s single, 74 tok/s over 2 streams | `loom-serve` on `rdna://0` |
| `dual_target.py` line 228 is a no-op on files containing `target.decl @device` | source read |
| Public converter `flash2_rdna4.to_rdna4()` **succeeds only on `_ts2`** | inspection script run on [gpu-host] |
| `_swa` and `_partial_swa` changed between HF revisions `9b1eedd` and `277f099`; `_ts2` and `_partial` are byte-identical | per-kernel sha256 |
| Package came from a **modified** kit (`generator.kit.modified: true`, `example: null`), so a stock `port.sh` rebuild will not reproduce it | `llm_config.json` |

## Why the converter fails on three of four families

The published kernels are **peeled**: the hot loop is followed by a once-executed tail pass whose SSA
names carry a `_pt` suffix (`%pi0_0_pt`, `%pt0_f_pt`, `%pt0_h_pt`). The converter's regexes are
suffix-unaware:

1. The P^T deletion regex `^ *%pi(\d+)_0 = vector\.extract .*?^ *%pt\1_f = vector\.interleave.*?$`
   matches only the unsuffixed occurrences, so 2 of 4 blocks are deleted and
   `vector.interleave` survives in the `_pt` pass -> final assert fires.
2. The fptrunc rewire `(%pt(\d+)_h = vector\.fptrunc )%pt\2_f : vector<16xf32>` misses
   `%pt0_h_pt`, leaving a 16-wide fptrunc next to 8-wide operands.
3. The operand-line filter narrows `_pt` mma/mask lines but not `%pt\d+_h_pt`, so a relaxed assert
   would ship a type-inconsistent kernel.

Two further defects in the *successful* `_ts2` output, found by reading it:

4. **Relative-bias distances still use the gfx11 row layout.** `%d0_kb = scalar.subi %dbase, %half32`
   with steps `%c2_i32…%c14_i32` encodes `2i + half`, while the same file's `%row_off` now encodes
   `8h + i`. Wrong whenever `rel_bias` is live. The converter has no substitution for this at all.
5. **Use-before-def:** the converter's `%iota16` rewrite references `%lane_h8_i32`, which the
   converter defines later in the `%row_off` substitution. Only fixed by hoisting.

Also note: the *swa* `%col_base ... %lane_half` count of 0 is **not** the failure cause — the passing
`_ts2` also has 0. The failure is the residual `vector.interleave`/`%pi0_0` check.

## Plan (from the master architect, verbatim in `reference/architect-plan.md`)

1. **Converter** (`flash2_rdna4.py`): add `((?:_pt)?)` suffix groups to the P^T delete, fptrunc
   rewire, operand filter, `%qh`, `%m*_*` lines; add the relative-bias base/step transforms
   (`%half32` -> `%lane_h8_i32`, steps -> `%r4_c1..7_i32`); hoist `%lane_h8_i32` and the `r4_c*`
   constants; derive expected counts from the text instead of hardcoding; fail closed on unknown
   suffixes.
2. **Twins**: regenerate all four with `twin_names(to_rdna4(...))`; golden-diff the new `_ts2` twin
   against the staged one, permitting only the hoist and relative-bias changes.
3. **Incremental dispatch** (`incremental_dispatch.py`): the four families are launched by **direct
   `kernel.launch` lines**, not existing `template.apply` selectors, so create selectors with both
   providers (namespace `sel_f2_*` to avoid collision with 2,184 existing selectors), mark the four
   base kernels `target(@rdna3)`, insert twins immediately after each base, insert decl/defs before
   the first `command.def`, replace launch lines with `template.apply`, never touch the file in place,
   and abort on any hunk outside that whitelist.
4. **Offline gate**: `loom-link <full llm.loom> --mode=link --to=text --require-resolved-config
   --root=<kernel>`, then `loom-compile --target=gfx1201`. Standalone compiles of extracted kernels
   are useless (`SYMBOL/002` on `@g_tile_adjacent`/`@g_kv_offset`).
5. **Runtime gates**: (a) gfx1151 must produce identical greedy tokens before/after the patch;
   (b) gfx1201 vs gfx1151 token agreement >= 99% with near-tie attribution; (c) a kernel-level A/B
   harness with non-zero relative bias and key counts that are not multiples of 32, which the buggy
   staged twin must fail.

## Status

- [x] Provenance, failure reproduction, root cause, converter failure analysis
- [x] Architect plan
- [x] Phase 1 converter patch
- [x] Phase 2 twins + golden diff
- [x] Phase 3 incremental dispatch
- [x] Phase 4 offline link/compile gate
- [x] Phase 5 runtime gates on the idle R9700 (3/3 identical)
