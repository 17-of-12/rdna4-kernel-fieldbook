# Prefill waste fixes (2026-11-26) — equivalence evidence

Task: two prefill waste fixes, implemented and equivalence-proven on the
[ci-host] emulator (no card access). Both are text-exact patches of the
deployed program, `3037bff8d13c88a2…` (6,054,850 B), through pinned
patchers with fail-closed probes.

## Variants

| variant | file | sha256 (first 16) | patcher |
|---|---|---|---|
| deployed (base) | `tmp/reproduce/guarded.loom` | `3037bff8d13c88a2` | — |
| f2hoist | `tmp/reproduce/f2hoist/llm.f2hoist.loom` | `b692f3e3882df0f9` | `make_f2_hoist.py` |
| embednx | `tmp/reproduce/embednx/llm.embednx.loom` | `bb8f80e93660dca4` | `make_embednx.py` |

Regenerate: `./tools/c2/reproduce_program.sh tmp/reproduce [f2hoist|embednx]`
(the script verifies the deployed input hash and every variant hash and
refuses a wrong input; each patcher has a `--selftest` exercising its
fail-closed probes, including the bare-guard decoy in the ts2 kernels and
the bank-copy decoy launch in the embednx patch).

## What each patch does

### f2hoist

In all four flash2 partial kernels
(`g_ink_attention_flash2_partial[_rdna4]`, `..._swa[_rdna4]`), the 13-line
prologue block (tiles entry load, first-token select, kv row/col address
math — everything the guard only *uses*) is moved from before the
`scf.if %listed {` guard to the first statements inside it. In the base the
`%listed` count load (`tiles[half]`) already precedes the guard — it must,
it *is* the guard. Dead workgroups (`%tile >= L`) stop executing the entry
lookup and the address arithmetic. The ts2 kernels carry an
identical-looking guard with no such block (bare guard, decoy) and are
untouched — the probes require the full block and fail closed otherwise.

### embednx

Base flow in llm_advance and llm_verify:

    g_embed : x[t] = dequant(token_embd[id[t]])        (raw, unweighted)
              h[t] = rmsnorm(x[t]) * token_embd_norm
    copy    : if t >= 64  (%gemm flag = index.cmp uge %t 64)
                 g_ink_copy_buf_lv  x[t] = h[t] for live rows only (info live word)
               else
                 g_ink_copy_buf     x[t] = h[t] for all rows

g_embed's x store is fully redundant with the copy *except* that the copy
is the only place the live mask is applied to x: for t >= 64, dead rows
keep g_embed's raw dequantised value, which persists in the residual
stream (masked adders, e.g. g_ink_add_lv, never touch it). The patch makes
g_embed apply that mask itself:

  1. g_embed gains an `%info` parameter (the same t×4 i32 buffer:
     row, position, live, span) and computes
     `%unmasked1 = (tokens < 64)`, the complement of the launch sites'
     `%gemm` predicate.
  2. The x store writes `%hv` (rmsnorm·weights, the h value) when
     `%unmasked1 OR live`, else `%normalized` (the raw value) —
     byte-identical to base+copy in both arms, live and dead.
  3. The copy dispatch is deleted: the `scf.if %gemm` 5-line block in
     llm_advance and the single `g_ink_copy_buf` launch in llm_verify.
     Both g_embed launch sites pass `%info`.
  4. The `g_ink_copy_buf` / `g_ink_copy_buf_lv` kernel defs are kept —
     still used by the bank-rotation copies (x → bank_last).

## Equivalence proof ([ci-host] emulator, gfx1201_r9700 preset)

Method: the loom-bridge harness. Base-side and variant-side kernels are
compiled with
`loom-compile --format=amdgpu-hsaco --target=amdgpu:gfx1201 --root=@<kernel>`
and launched on **byte-identical inputs** (deterministic splitmix streams;
NaN-proof byte sets under fp8/f16/int8 interpretations simultaneously),
output buffers compared byte-for-byte. Inputs, specs, per-run plugin
counters and generators live in `/tmp/prefill-ab/` (`gen_prefill_inputs.py`,
`gen_embed_inputs.py`, `gen_emb_tests.py`).

Emulator determinism was verified directly (a base g_embed re-run on
identical inputs is byte-identical) before trusting any byte-identical
gate.

### flash2 hoist gates (all PASS)

| shape | kernel | grid | workgroups | live | dead | out bytes | result |
|---|---|---|---|---|---|---|---|
| f2-64 | g_ink_attention_flash2_partial_rdna4 | 16×8 | 128 | 8 | 120 | 200,704 | base == variant |
| f2-256 | ditto | 64×8 | 512 | 8 | 504 | 786,432 | base == variant |
| f2-512 | ditto | 128×8 | 1024 | 8 | 1016 | 1,572,864 | base == variant |
| f2swa-256 | g_ink_attention_flash2_partial_swa_rdna4 | 64×8 | 512 | 8 | 504 | 786,432 | base == variant |

Shapes: single listed partial block (`tiles[t/2]=1`, entry token 0) →
8 live workgroups (1 tile × 8 kv) of the full `4·t/16 × 8` grid;
t ∈ {64, 256, 512} brackets the dead table. SWA: one span, length 256,
`swa_off=0`. Observed dead-workgroup counts (L=1): t=64 → 120 of 128 dead,
t=256 → 504 of 512, t=512 → 1016 of 1024 — the 96%-dead prefill waste the
hoist removes at instruction level.

RDNA3 partials do not compile for the gfx1201 preset (target record
`@rdna3` incompatible); the f2hoist variant's
`g_ink_attention_flash2_partial` was bounds-checked by compiling for
`amdgpu:gfx1100` (HSACO `d552dcd9f01d934d…`, 66,552 B, clean). The moved
block is textually identical across the four partials.

HSACO shas (base → variant): f2 rdna4 `53c2cbbc5c1ffb2c` →
`e167b9fe8deb1ecc`; f2 swa rdna4 `bc5f2453a917cb09` →
`152f17ab3e62d4b9`. The rdna4 f2 disassembly confirms the move: base has
four scalar global loads before the guard branch, the variant one (the
`%listed` count) with the rest after it.

### embednx gates (all PASS)

The base side runs the real two-dispatch chain; the variant side runs the
single patched g_embed (7 args, info included). Final base-chain x =
g_embed's x with the copy's output on the rows the copy wrote.

| test | arm | t | dead rows | h | final x (all rows incl. dead) |
|---|---|---|---|---|---|
| embA | masked (t ≥ 64, copylv) | 256 | {5, 77, 200} | byte-identical | byte-identical |
| embB | unmasked (t < 64, copy) | 32 | {3, 21} | byte-identical | byte-identical |

The dead-row case is the strong one: in the masked arm the base copy
skips dead rows, so x[dead] = raw dequantised value; the variant's in-kernel
mask (`%unmasked1 OR live`) writes exactly that. An early unmasked
iteration of the patch (store %hv for all rows) failed precisely this gate
— dead rows differed — and was replaced by the masked design.

HSACO shas: g_embed base `1eb5fcc2fa80fbdf` → variant `9ebd65fd333f23b9`;
copylv base `1665ec572acb303a`; copy (unmasked) base `9a3b0542ee23bb10`.

## Counters (throughput plugin, per dispatch)

### flash2 hoist — wave_instructions / global, base → variant

| shape | workgroups | wave_instr | Δ | Δ/dead wave | global | Δ/dead WG |
|---|---|---|---|---|---|---|
| f2-64 | 128 (3 wv/WG) | 366,344 → 359,768 | −6,576 | −18.3 | 9,464 → 8,384 | −9.0 |
| f2-256 | 512 | 420,488 → 393,176 | −27,312 | −18.1 | 20,984 → 16,448 | −9.0 |
| f2-512 | 1024 | 492,680 → 437,720 | −54,960 | −18.0 | 36,344 → 27,200 | −9.0 |
| f2swa-256 | 512 | 405,416 → 378,608 | −26,808 | −17.7 | 19,592 → 15,056 | −9.0 |

Dead waves = dead workgroups × 3 (96 lanes / 32). The hoisted block is
exactly 9 global-family + ~18 total instructions per dead wave, removed
from every unlisted workgroup; live work is unchanged. The saving scales
∝ t (the dead count is ~t·(4/16 − L·4/t)·8 ≈ (4t/16 − 4L)·8 for L≪t).

### embednx — wave_instructions / global

| arm | side | dispatches (WGs) | wave_instr | global |
|---|---|---|---|---|
| masked, t=256 | base (g_embed + copylv) | 2 (256 + 768) | 718,336 + 167,844 = 886,180 | 26,880 + 27,540 = 54,420 |
| masked, t=256 | embednx (g_embed) | 1 (256) | 765,696 | 29,696 |
| masked, t=256 | Δ | −1 | **−120,484 (−13.6%)** | **−24,724 (−45.4%)** |
| unmasked, t=32 | base (g_embed + copy) | 2 (32 + 96) | 89,792 + 16,704 = 106,496 | 3,360 + 1,920 = 5,280 |
| unmasked, t=32 | embednx (g_embed) | 1 (32) | 95,712 | 3,712 |
| unmasked, t=32 | Δ | −1 | **−10,784 (−10.1%)** | **−1,568 (−29.7%)** |

The variant g_embed costs more than the base g_embed (the masked select,
live-word load, and the second store value path: +47,360 wave instr at
t=256, +6.6%) but the removed copy dispatch costs 167,844 (t=256) /
16,704 (t=32). Net negative in both arms; the copy scales ∝ t×3 WGs so the
absolute saving grows with t, and the variant's added cost scales ∝ t
inside g_embed.

## The bigger cut (not taken, by scope)

A full buffer-driven launch for the partials — `workgroups(…)` derived
from the listed buffer via a `[buffer]` grid spec (already used in this
program, e.g. `g_gemm_gated_fused` and the `_listed` kernels use
multi-arg grid specs) — would shrink the grid from `4·t/16 × 8` to
`4·L × 8` workgroups and eliminate the dead workgroups entirely (t=256,
L=1: 512 → 16 WGs: the −504 dead workgroups above plus the guard overhead
on live ones). It is a larger ABI change: the launch must take the tile
list buffer as a per-layer grid argument (the list is materialized before
the launch — the split runs first, writing `flash_tiles`). The hoist is
the cheap first step; the buffer-driven grid is the follow-up.

## Pitfalls hit

- **NaN payloads are per-binary.** Test tables must be NaN-proof per field
  width: byte-level exclusion of 0x7F/0xFF is not enough when a 2-byte f16
  scale is possible (0x7C exponent bytes). NaN results are deterministic
  per HSACO but their payloads differ between base and variant codegen, so
  NaN-contaminated inputs show up as spurious "outputs differ". Structured
  byte sets (≤ 0x3C, plus 0x38) are safe under fp8/f16/int8
  interpretations simultaneously.
- **The dead-row gate caught an inverted mask.** The first embednx design
  (store %hv for all rows, rely on "dead rows are never observed")
  passed all-live comparisons but differed on dead rows, where x
  persists in the residual stream through the masked adders. The masked
  in-kernel design makes the dead-row case byte-exact and is what ships.
- **`loom-compile` target records are strict**: `@rdna3` kernels will not
  compile for `gfx1201` (or vice versa) — pick the kernel pair matching
  the preset, bounds-check the other arch with its own target.
- **The plugin sink** (`$QUAL/guest/plugin-out`) is overwritten per run:
  capture the logs immediately after each dispatch you care about.
- **/tmp is a quota-limited tmpfs** on this box: the 492 MB token_embd
  test table must be shared (hardlinked) across workdirs, not copied.
