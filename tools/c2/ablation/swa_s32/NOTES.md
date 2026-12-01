# SWA partial-store repartition 128×8 → 32×32 (s32)

Status 2026-11-28: **built, pinned, proof-checked, emulator-measured, end-to-end
bit-exact; not deployed, not timed on hardware** (card plan in
`kernel-autotune/SWA-TWIN-1.6MS.md`).

## What the change is

The SWA span kernel splits each session's ≤1024-key sliding window over
`z = 128` workgroup slots, 8 keys each, and writes one 512 B partial slot per
(split, head) to `po`; `g_ink_attn_combine_l1` re-merges the 128 partials.
The variant repartitions to `s_need = (nk + 31) / 32` (32 splits × 32 keys
at the full window) in three places, with the combine change made
**sliding-conditional** so the full-attention path keeps `(nk + 7) / 8`:

1. `g_ink_attn_split_swa_span` — `%s_need_w = index.div %nk31_b, %c32i`
2. `g_ink_attn_split_swa` (the t==1 sibling) — same
3. `g_ink_attn_combine_l1` — `scf.select %is_swa_i, (nk+31)/32, (nk+7)/8`

Patcher: `make_swa_s32.py` (this directory). Text-exact, 5 substitution
sites, fail-closed on site count, decoy probes (the full-attention `(nk+7)/8`
in combine's non-sliding branch and both `sconv` kernels are required to be
untouched), selftest (`--selftest`). Pinned to the live serving program
`648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e`
(5,872,150 B). Output `llm.swas32.loom`
`9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504`
(5,872,660 B, +510). Reproduce:
`./tools/c2/reproduce_program.sh <outdir> swa-s32` (builds the headp40v2
prereq chain from the pinned guarded base if absent; verifies every step).

## Why the bytes move

Operating shape (spans=4, t=4, full 1024-key window per session, the card's
launch config `{x:4, y:8, z:128}`), per dispatch, unique bytes:

| region | base (128×8) | variant (32×32) |
|---|---|---|
| KV ring read (2 rings × 1040×8×32×4×f16, 1024 keys used × 4096 B/key × 4 sessions, exactly-once by the partition) | 16.0 MiB | 16.0 MiB |
| `po` write (view `[t]×24×256×32×4×f32`, 512 B/slot; all grid slots written — data below s_eff, sentinels at/above) | 6.0 MiB | 1.5 MiB |
| `pm`+`pl` write (`[t]×24×256×f32`, m/l per slot) | 0.094 MiB | 0.023 MiB |
| q/r/rel-bias reads | 0.17 MiB | 0.17 MiB |
| **unique total** | **22.3 MiB** | **17.7 MiB** |

Card measurement (spanfault re-run, `results-spanfault-20261127/`, 3 replays,
device_tick, identical 0 ppm): base dispatch = **40,640 ns** → 574 GB/s =
**89.3% of the 643 GB/s floor** for its byte set. The variant's byte set
drops 4.5 MiB (−20.2%): at unchanged 89% efficiency, 17.7 MiB / (0.893 ×
643 GB/s) ≈ **33.2 µs** (−18%). The KV read (16 MiB, 90% of the variant's
bytes) is untouched — it is the model's 1024-key window in f16.

## Why it is legal

- **Partition** (Lark, `tmp/lark/lean/Lark/SwaSpanPartition.lean`, builds
  clean, axioms only propext/Quot.sound): `spanNeed32_bound` — under the
  kernel's own assumption `1 ≤ nk_min ≤ 1024`, `s_need = (nk+31)/32 ≤ 32`,
  so `s_eff = min(s_need, 256) ≤ 32`: no launch activates a slot ≥ 32.
  `spanPartition_1024_32` — the divisor-independent `spanPartition`
  instantiated at the full window: every key owned exactly once by slot
  `k/32`, slots ≥ 32 own nothing. `spanNeed32_1024`: tight at 32
  (`(1024+31)/32 = 32`); `chunkSize_1024_32 = 32` and `32 × 32 = 1024` —
  the full-window partition is exact, no ragged chunk. Non-vacuity
  witnesses: `span31_owns_1023`, `span32_owns_nothing`.
- **Window cannot exceed 1024**: same three-point argument as the z128
  variant (swa_z128/NOTES.md) — compiled constants `%cWIN1 = 1023`,
  `%cEXT = 1024`, no launch argument carries a window; model config
  `sliding_window: 1024`; the proof uses the kernel's own `nk_min ≤ 1024`
  assumption.
- **Combine**: reads `[0, s_eff)` with the same s_eff formula (now the
  sliding-conditional one); the full-attention branch is byte-identical to
  the live program (decoy-checked by the patcher).
- **Merge math**: the combine is an online-softmax merge
  (`m' = max(m1,m2); l' = l1·e^{m1−m'} + l2·e^{m2−m'}; a' = a1·e^{m1−m'} +
  a2·e^{m2−m'}`) over a different chunking — re-association only.

## Equivalence gate (emulator, end-to-end)

Harness (`[user-home]/swa/`): the bridge runs each program's **own**
`g_ink_attn_split_swa*` kernel on crafted fixtures, then each program's own
`g_ink_attn_combine_l1` + `g_ink_attn_combine_l1_merge` on its own partials;
final products compared. No reimplementation of the `mfx` dialect
(no public op semantics; the merge is executed, not emulated).

- **span-deep** (4 sessions, full window — the operating shape) and **t1**
  (1 session, full window):
  - Q8-quantized gated output: **0/12,288 and 0/3,072 flipped bytes** —
    bit-exact; re-association error does not reach the int8 grid.
  - Merged f32 state (recomputed in numpy in both kernels' exact merge
    order): m 0 ulp, l 0 ulp, a ≤ 5 ulp (≤ 5e-7 relative) — t1; span-deep
    within the same bound.
- **Instruction census** (instruction-mix, kernel_name-matched):

| stage | base → variant (span-deep) | base → variant (t1) |
|---|---|---|
| split wave-instr | 17,940,480 → 14,954,496 (**−16.6%**) | 3,287,040 → 2,904,576 (−11.6%) |
| split workgroups | 4096 → 1024 (tick-span-verified) | 1024 → 256 (tick-span-verified) |
| combine wave-instr | 948,096 → 268,032 (**−71.7%**) | 237,024 → 67,008 (−71.7%) |
| merge wave-instr | 43,296 → 43,296 (0) | 10,824 → 10,824 (0) |
| total wave-instr | **−19.4%** | −15.6% |
| host sim wall (3 stages) | 1.0922 → 0.7810 s (**−28.5%**) | 0.2538 → 0.1847 s (−27.2%) |

The emulator has no latency model; the byte model above is the card-side
predictor, and the card plan below pre-registers the acceptance rule.

## What only the card can check

In-situ dispatch time at the operating shape (L2 residency of the 16 MiB KV
read, wave scheduling at 1024 vs 4096 WGs, the combine's −71.7% loop work
translating to ns), plus the four-session end-to-end oracle. Plan:
`kernel-autotune/SWA-TWIN-1.6MS.md`.
