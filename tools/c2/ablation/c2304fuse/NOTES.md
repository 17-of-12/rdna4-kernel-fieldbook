# Fusion B — c2304 state tail 3 -> 2 (candidate, bridge-verified 2026-11-26)

Fuses the three-launch c2304 state tails that `llm_advance` runs per
add-bearing tail (the t > 1, non-gemm branch) —

    g_ink_sconv_stat_c2304 (3-tap conv, x * 1/sqrt(5) -> y2)
    g_ink_sconv_commit_c2304 (3-tap raw ring commit)
    g_ink_add (x = ffn_inp + y2, unconditional)                (3 launches)

into two, mirroring what the deployed program already does at t==1 (single
kernel `g_ink_sconv1_stat_add_c2304`, which fuses stat+add+commit):

    A  g_ink_sconvt_stat_add_c2304  per-token: conv + 1/sqrt(5) + add (x out)
       g_ink_sconvt_stat_add_c2304_lv  same, skips dead tokens (x untouched)
    B  g_ink_sconv_commit_c2304     per-span: raw ring-row commit (shared)

`tools/c2/ablation/make_c2304fuse.py` is a text-exact, fail-closed patcher
pinned to the deployed bundle `8d6a44e77e1c…` (`tmp/reproduce/bundle/llm.bundle.loom`):

    python3 tools/c2/ablation/make_c2304fuse.py tools/c2/ablation/c2304fuse \
        tmp/reproduce/bundle/llm.bundle.loom

Output: `tools/c2/ablation/c2304fuse/llm.c2304fuse.loom`
(2026-11-26 build: sha256 `1e1276554832ff05e2ff7186f7d26f2476d0125e614ba2f7e42d98f39ba05322`,
5,833,074 B; **88 add-bearing tails replaced (3 -> 2 launches each)** — all in
`llm_advance`; see Finding 1 for why `llm_verify` is untouched). Launch
census after patching: stat_c2304 192 -> 104, add+add_lv 264 -> 88,
commit_c2304 96 -> 96 (shared, unchanged), +176 fused launch lines
(88 tails x 2 gemm-branches). The two fused kernels are inserted before
`g_ink_attn_split_swa`.

Per 48-step ring cycle in `llm_advance`: 88 fused tails = 40 steps x 2 tails
(fp + ap) + 8 steps x 1 tail (the fp tails of steps 0, 6, 12, ..., 42; their
ap tails carry no add branch and are 2-launch already - nothing to fuse).
That is **88 visits/decode step** (measured patcher count; the plan line
"40 visits" undercounted - it was the SWA-step count and forgot that FULL
steps carry the same c2304 tails and that each step carries two).

## Semantics notes (verified against the deployed kernels)

- A copies `g_ink_sconv_stat_c2304`'s per-token 3-tap conv (tap rule
  row = (3 - back) + rel, tap3 always cur[token]) with the deployed
  `1/sqrt(5)` scale (`0.4472135954999579`), then adds `ffn_inp` in the same
  kernel (the `g_ink_add` body: `x = a + b`, vector<4xf32>).
- Dead-token behavior is split exactly like the deployed pair: the non-lv
  fused kernel writes `x = ffn_inp + 0` for dead tokens (as `g_ink_add`
  does, unconditionally); the `_lv` kernel skips dead tokens entirely (as
  `g_ink_add_lv` does), and is placed in the gemm branch.
- The shared commit is byte-for-byte the deployed `g_ink_sconv_commit_c2304`
  (ring offsets `origin_base + slot*79872 + off`, off_fp = 52224 in the
  fp tails; the per-slot layout is [c1024 k | c1024 v | c2304 ap | c2304 fp],
  3 x 2304 f32 = 27648 B per c2304 ring).
- The fused kernel does not write the arena (ring reads only), so the commit
  starts from the untouched arena in the fused chain.

## Equivalence runs (rocjitsu bridge, emulator)

    bash tools/c2/ablation/c2304fuse/run_bridge2.sh          # b2f b4p b1p
    bash tools/c2/ablation/c2304fuse/run_bridge2.sh b4p      # one case

Regenerates the fused program (pinned) and the reduced base program
(`make_c2304_reduced.py`: stat/commit/t1-twin/g_ink_add + gdn helpers, with
the t1-convention `chan_off` assume — the deployed kernels do not compile
standalone, TARGET/005, same necessary deviation as the siblings), compiles
the base kernels from the reduced program and A from the fused program, and
per case runs the base 3-launch chain (deployed order, non-gemm `g_ink_add`
branch), the fused 2-launch chain, and (b1p) the deployed t1 twin, against
the same deterministic metadata/info/origins/arena (`gen_bridge2_inputs.py`,
splitmix64, one seed per case), and byte-compares the x outputs and the
final 8 MiB arenas (`diff_state.py`: c2304 fp ring region
[6,822,912 .. +27,648), all other bytes the 0x5A sentinel).

Cases: `b2f` (t=2, fresh), `b4p` (t=4, populated ring, token 2 dead),
`b1p` (t=1, populated ring).

Result, 2026-11-26 (bridge emulator, SDK 0.3.0 HSACOs, gfx1201):

    b2f: base(3-launch) vs fused(2-launch): x + ring + whole arena BYTE-IDENTICAL
    b4p: base(3-launch) vs fused(2-launch): x + ring + whole arena BYTE-IDENTICAL
    b1p: base(3-launch) vs fused(2-launch): x + ring + whole arena BYTE-IDENTICAL
    b1p: base(3-launch) vs deployed t1 twin: x + ring + whole arena BYTE-IDENTICAL

## Emulator counts (plugin counters, host sim)

wave_instructions / global instructions / workgroups per launch
(t=2 = b2f, t=4 = b4p, t=1 = b1p):

| chain | t | wave_inst | global | wg | dispatches |
|---|---|---|---|---|---|
| base | 2  | 28,776 (20,304+7,272+1,200) | 3,948 | 33 | 3 |
| fused | 2 | 28,008 (20,736+7,272) | 3,744 | 27 | 2 |
| base | 4  | 48,768 (38,448+7,920+2,400) | 6,600 | 57 | 3 |
| fused | 4 | 47,016 (39,096+7,920) | 6,192 | 45 | 2 |
| base | 1  | 21,984 (12,600+8,784+600) | 2,766 | 21 | 3 |
| fused | 1 | 21,528 (12,744+8,784) | 2,664 | 18 | 2 |
| deployed t1 twin | 1 | 7,560 | 1,656 | 9 | 1 |

CORRECTION (2026-11-26, fullc2304 re-verification): the b4p base
global column was mis-transcribed (6,592); the raw per-dispatch
counters (5,040+1,152+408) sum to 6,600.

Per c2304 visit removed: 1 dispatch; wave instructions −768 (t=2) /
−1,752 (t=4) / −456 (t=1). The saving is dispatch-dominated: `g_ink_add` is
a tiny per-token kernel (1,200 wi at t=2), and the fused kernel costs
+432/+648/+144 wi over `stat` alone at t=2/4/1 (the extra ffn_inp load and
add). At 88 visits/step: **88 dispatches/step** (measured patcher count).

## Card plan (for the card window, §31 methodology)

- **What to time**: the CHAIN span in device ticks (10 ns/tick). Base:
  `stat -> commit -> add` (3 dispatches); fused:
  `sconvt_stat_add_c2304 -> commit` (2 dispatches). 5 profiled replays x 3
  runs = 15 chain-span samples per case; report median + p10/p90.
- **Cases**: t=16 pop (the decode-batch shape with a live ring), t=16 fresh,
  plus t=1 (the deployed t1 twin is the natural control there).
- **Control**: the fused program (B) carries the base kernels (stat/commit/
  add), so the base chain measured inside B is the same-run control.
- **Pre-registered rule**: ship if fused < base by >= 1 dispatch of launch
  overhead (~0.54 µs at t=16 per §31's ~540 ns/launch) in the median chain
  span on the t=16 cases AND the same-run base-inside-B stays within 100 ns
  of base-inside-A AND the A0/B0 oracles are byte-exact vs the bridge
  reference (this NOTES' b4p-equivalent t=16 arena/x dumps). If the gap is
  < 0.54 µs, report as dispatch-only saving (the kernel-work delta is
  ~neutral-to-negative: the fused kernel costs +~2.6k wi over stat at t=16
  vs +2.4k wi of the removed add).
- **Expected saving (plan-line scaled, label it)**: ~0.26 µs kernel-work
  (7,000 wi x 3.7e-5 ns/wi, calibrated on this run's t=16 A-chain) + 0.54 µs
  dispatch ≈ **~0.8 µs/visit**. At **40 visits/step** (the plan line):
  ~32 µs/step; at the **measured 88 visits/step**: ~70 µs/step
  (≈0.07 ms/step). Both figures are plan-line scaled from an isolated
  quiet-card chain; production interleaving may differ.
- **Correctness on the card**: A0/B0 oracles byte-exact vs the bridge
  reference, transitivity as §31.
- **Scope note for the card**: the patcher fuses only `llm_advance`'s 88
  tails. The `llm_verify` mirror tails run a different commit kernel
  (`g_ink_sconv_commit_cap_c2304`, Finding 1) and are NOT fused by this
  change - the card measures the advance chain, and the verify-side fusion
  is a separate candidate.
- **Fixture gate**: any new fixture must carry the program-hash provenance
  stamp (RESULTS.md §31 gate).

## Findings

1. **`llm_verify` c2304 tails use a different commit kernel.** The verify
   command's add-bearing tails run `g_ink_sconv_commit_cap_c2304` (with an
   extra `%sc_cap` argument - a capped commit for verification spans)
   instead of `g_ink_sconv_commit_c2304`, so the patcher's pattern
   correctly does not match them: 88 tails fused in `llm_advance`, 0 in
   `llm_verify`. A verify-side fusion would need a cap-aware fused kernel
   (its own candidate; semantics of `%sc_cap` to be read before any patch).
2. **Dead exported sconv16/sconvt1 kernels in the bundle.**
   `g_ink_sconvt16` and `g_ink_sconvt1` (and the c1024 SWA
   `g_ink_sconvt_swa_kv_prep_store`'s batched sibling naming) are exported
   `kernel.def`s that no `llm_advance`/`llm_verify` step launches - the
   deployed SWA c1024 path uses `g_ink_sconvt_swa_kv_prep_store` (fused,
   the §31 campaign) for t>1 and `g_ink_sconv1_swa_kv_prep_store` for t==1.
   Dead code the `deadcode` campaign pass could drop.
3. **Step 47 kv_prep_store assume mismatch** and the **t1 vs batched
   rsqrtf<afn> discrepancy** are recorded in
   `tools/c2/ablation/fullfuse/NOTES.md` (Findings 1-2 there).
