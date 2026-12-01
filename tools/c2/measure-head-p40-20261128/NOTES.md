# head GEMM A/B: q8 vs 4-bit (p40) head at the real batching shape

Open 2026-11-27. Card: [gpu-host] (192.168.4.15), R9700 (GPU-df296ae94fa9916a).
Live program: `13762314b8c0…` (comb_l1, 5,872,118 B), verified.

## Question

The 2026-11-27 fulladv run (sibling directory) measured `g_head_mv_t4_q8` at
**825.4 µs p50** with the ten mid-tier MoE/attention kernels at 35–79 µs, so
~95% of the dispatch sum is the head, measured at `--batch-size=1` with zero
fixtures. Two numbers are missing before anyone optimizes the kernel:

1. **Amortisation.** Is the head shared across the four concurrent sessions
   or paid four times? `@llm_advance` launches ONE head kernel for all spans
   (the t4 kernel walks the 200,058 weight rows once and dots each row
   against up to 4 activation rows), so the program already amortises — but
   the cost of a 4-row head vs a 1-row head has never been measured at the
   same clock state. If t4 ≈ t1, a single-session step pays the same head
   and its per-step share is the full 825 µs. If t4 ≈ 4×t1, batching is the
   lever and the per-session share is t4/4.
2. **The byte lever.** Where do the head's bytes go, and is it at the
   bandwidth wall? If so, the only levers are fewer bytes / fewer reads.

## Byte accounting (operating shape, depth 124,434)

Geometry from the deployed program (kernel constants) + MODEL-GEOMETRY.md:
vocab 200,058 rows, hidden 2,304 = 72 groups of 32, grid 1,563 chunks ×
128 rows, 96 lanes.

| case | kernel | weights B | h B | partials B | logits B | total B | roofline @640 GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| t1 | g_head_mv_q8 | 489,741,984 | 2,880 | 12,504 | 800,256 | 490,557,624 | 766.5 µs |
| t4 | g_head_mv_t4_q8 | 489,741,984 | 11,520 | 49,936 | 3,201,024 | 493,004,464 | 770.3 µs |
| t1p40 | g_head_mv_q8_p40 | 259,275,168 | 2,880 | 12,504 | 800,256 | 260,090,808 | 406.4 µs |
| t4p40 | g_head_mv_t4_q8_p40 | 259,275,168 | 11,520 | 49,936 | 3,201,024 | 262,537,648 | 410.2 µs |

- q8 weight walk: 200,058 rows × 2,448 B (rows ≥ 200,058 are masked — the
  kernel's `%vocab` clamp — so the padded 201,024-row view does not cost
  extra). The view is 492,106,752 B; the walk is 489,741,984 B.
- p40 weight walk: 200,058 rows × 1,296 B (16 B packed 4-bit + 2 B e4m3
  scale per 32-element group — the same format as the deployed nvfp4 MoE
  weights).
- h: per token 72×8 i32 quant codes (2,304 B) + 72×2 f32 scales (576 B).
- partials: [spans]×1,563×2 i32. logits: [spans]×200,064 f32 (the kernel
  writes the full padded vocab per span).

Reconciliation with the earlier "563 GB/s = 88% of peak" (RESULTS §2026-11-22,
0.87 ms): 489,741,984 B / 0.87 ms = 562.9 GB/s — weights-only arithmetic,
consistent. Yesterday's 825.4 µs gives 593 GB/s weights-only (92.7% of the
640 GB/s measured peak, the 2026-11-22 c256-window figure) or 594 GB/s
all-in. Either way: **the head is at the bandwidth wall; the kernel is
already ~90%+ efficient.** The levers are fewer bytes, not better tiling.

## The lever (already in the program)

The live program already carries a 4-bit target head, built for the dspark
draft path:

- `g_head_mv_{,t4_,t8_,t16_}q8_p40` — structural siblings of the q8 kernels
  with `%row_bytes = 1296`, `%block_bytes = 18`: `g_q4_0_icodes` unpacks the
  4-bit codes to 8-bit and the same `vector.dot4i<s8s8>` integer dot runs,
  dequantised with the e4m3 scale in f32.
- The `%w_phead` bank's `"output.weight"` (259,275,168 B) is the TARGET's
  output head converted **at load time** by the package's
  `head_weights.loom` policy (`llm_prep_q8_0_q4_0`: 14,404,176 blocks ×
  34 B q8 in → 18 B out; "no converted checkpoint is written or published").
  The q4 tensor exists on every load of the production package — no
  repackaging is needed.
- `@llm_dflash_propose` already consumes it (the proposal head); the decode
  (`@llm_advance`) and verify (`@llm_verify`) paths still use the q8 bank.

The variant (program half) is `headp40` in `tools/c2/reproduce_program.sh`
(`tools/c2/ablation/make_head_p40.py`, pinned to 13762314…): both commands
gain the `%w_phead` launch parameter (second position — the leading
weight-bank parameters are stage-bound, as in `@llm_dflash_propose`), their
`%head` parameter moves to `%w_phead, "output.weight" : view<259275168xi8>`,
and both dispatch chains switch to the p40 family. The q8 head kernels stay
in the program, unreferenced. Build: sha256 `42f8a6862fbb…`, 5,872,186 B.
Full-module parse + the p40 root compile clean under loom-compile 0.3.0
(gfx1201); the p40 root's hsaco is byte-identical between live and variant.

**The lever is expressible in the program** (done: `headp40`). The
deployment also needs the service-program half: the advance/verify stage
bindings in prepare.loom must bind the new second parameter to the
llm_prep_q8_0_q4_0 output (the same buffer propose's stages bind to
%w_phead) — a package service-program change, tracked with the campaign.

Other levers, for the record:
- **Fewer reads via batching** — the program already batches the head
  (one kernel for all spans); nothing further is expressible.
- **Caching the transposed layout across steps** — the head is already
  row-major weights × column activations (no transpose to cache); a
  transposed-weight cache would halve nothing (each weight byte is read
  once per step either way). Not a lever.
- **Smaller/pruned vocabulary** — an engine + model change (200,058 → N),
  not expressible in this program alone.

## Pre-registered decision rules

Fixed before the first card invocation; written to
`results/rules.json` before any measurement; the verdict is computed from
them by `run_headp40.py`, never adjusted after seeing data.

- **R1 = median over rounds of t(t1)/t(t4)**
  - H1_SHARED (the 4-row head amortises): R1 ≤ 1.25
  - H2_PAID_4X (the head is paid per session): R1 ≥ 3.0
  - MIXED: otherwise — report both ratios, no GO.
- **Lever ratio** (branch chosen by the R1 verdict):
  - H1 → R = median_r t(t4p40)/t(t4), arm = t4p40
  - H2 → R = median_r t(t1p40)/t(t1), arm = t1p40
  - GO: 0.40 ≤ R ≤ 0.62 AND GBps(arm) ≥ 512 (0.80 × 640 GB/s)
  - NOGO_HIGH: R > 0.62 (bytes halved, time not — load-pattern bound)
  - SUSPECT_LOW: R < 0.40 (reads fewer bytes than declared — flag, do not
    claim; a kernel skipping loads would look like a false win)
  - The 0.40/0.62 band brackets the all-in byte ratios (t4p40/t4 =
    0.5325, t1p40/t1 = 0.5302) with a ±20% efficiency swing allowed
    between the 16 B/group and 32 B/group load patterns.

## Method

Module: 4 check.cases (t1, t4, t1p40, t4p40) + the two load helpers
(g_q8_0_icodes, g_q4_0_icodes) as verbatim slices of the live program
(kernel sha256s in `build_headp40.py` output; module 79,994 B; compiles
clean under loom-compile 0.3.0 gfx1201). No lower-bound patches were
needed (unlike 4 of the 40 fulladv kernels).

Fixtures: `fixtures/hp_meta_{t1,t4}.npy` — the real span packets
(count, length=1, start=124,434, row, first, flags=1), so the kernels
walk the production data path and select the real per-span token.
Weights and h are zero-filled (DRAM traffic is byte-count, not content —
fulladv policy). Oracles are self-comparisons of the logits buffer
(determinism only; the timing claim is independent of the oracle).

Driver (`run_headp40.py`, fulladv protocol via measure_span.py):
advisory lock → drain → stop `loom-serve-gfx12` → 2× t4 warmup with
sclk sampling (clock gate: peak ≥ 2095 MHz during warmup) → 3 rounds of
4 cases each, 1 replay per case per round, round r2 swapping the two
arms' order to cancel within-session drift → restore with completion
probe (all-or-nothing; a failure restores the service first).

Interleaving: r1 [t4, t4p40, t1, t1p40], r2 [t4p40, t4, t1p40, t1],
r3 = r1. Per-round ratios are medians across rounds.

## Equivalence status

This window measures dispatch time only (same claim class as fulladv).
The 4-bit head's correctness is NOT re-verified here: its kernel family
is already live in the deployed program (the draft path's proposal head)
and the q4 tensor is the package's own load-time conversion of the q8
head. Before any deployment the campaign must run the KL gate at depth
(variant logits vs live logits over real sessions) — the arithmetic
changes (q8 → 4-bit dequant), so byte-exactness does not apply and
emulator eq is the wrong gate by design.

## Run record

Card: [gpu-host] R9700, device amdgpu://GPU-df296ae94fa9916a (gpu_idx 1,
card3), power level forced high. Window 2026-11-27 18:35:14Z → 18:35:48Z
(34 s total: drain → zero in-flight confirmed → stop → 2 warmups → 12
cases → open → restore with completion probe, all-or-nothing held;
production untouched throughout). Module 191aff47f362… (79,994 B),
live program 13762314b8c0… verified active before start.

Clock gate: peak sclk during warmup **3273 MHz** (≥ 2095 floor).

| case | p50 (µs, median over 3 rounds) | eff GB/s | % of 640 GB/s roof |
|---|---:|---:|---:|
| t1 (q8) | 812.68 | 603.6 | 94.3 |
| t4 (q8) | 827.40 | 595.8 | 93.1 |
| t1p40 | 490.24 | 530.5 | 82.9 |
| t4p40 | 474.36 | 553.5 | 86.5 |

Per-round: R1 (t1/t4) 0.9815 / 0.9809 / 0.9845; lever (t4p40/t4)
0.5734 / 0.5733 / 0.5733; H2 branch (t1p40/t1) 0.6013 / 0.5729 / 0.6044.
Cross-run: t4 = 829.36 (this window, run 1) / 827.40 (run 2) /
825.44 (fulladv, 2026-11-27) — 0.24% spread over two days and one
driver change.

**Verdict: H1_SHARED / GO** (from pre-registered rules.json, unadjusted):

- **R1 = 0.9815 ≤ 1.25 → H1_SHARED.** The 4-row head costs the same as
  the 1-row head (−1.9%): the weight walk dominates, the 3 extra dot
  products are free. Batching does not meaningfully amortise the head —
  a single-session decode step pays 812.7 µs of head, 98.2% of the
  4-session 827.4 µs. The lever therefore helps regardless of session
  count.
- **Lever (H1 arm): R = t4p40/t4 = 0.5733** ∈ [0.40, 0.62] and
  **GB/s(arm) = 553.5 ≥ 512** → **GO**. Halving the weight bytes cut the
  head dispatch 42.7% at the real batching shape (−353.0 µs per step).
  Not SUSPECT_LOW (the arm is slower than its byte-ratio would suggest
  from q8, never faster): the 16 B/group load pattern runs at 553.5
  GB/s vs the q8 arm's 595.8 — 7 points of efficiency lost to the
  smaller group, still a net 42.7% wall win.

Step reconciliation (operating shape, §42): ~32.1 ms per-stream step
(124.46 tok/s aggregate ÷ 4 sessions). The q8 head is 827.4 µs = 2.58%
of the step; p40 removes 353.0 µs = **1.10% of the per-stream step**
(per session per token: 206.9 µs → 118.6 µs of head share, −42.7%).
Within the fulladv dispatch sum (39 measured kernels, 1,236.6 µs/step
at the operating shape — the 40th, g_ink_attn_split_span_l1, was
excluded for the reproduced page fault) the head (mv + select,
831.2 µs) is 67.2%. p40 removes 353.0 µs: dispatch time −28.5%, the
per-stream step −1.10%.

Efficiency note (t1p40 vs t4p40): 490.24 vs 474.36 µs — for the p40
family the 4-row kernel is 3.2% FASTER than the 1-row one (the q8
family has the opposite, 1.8%: 812.68 < 827.40). The 16 B/group load
pattern likes more work per load (better latency hiding); recorded,
not part of any rule.

Artifacts: `results/{table.txt,verdict.txt,results.json,rules.json,
manifest.sha256,run2.log}`; raw replays under
`/tmp/headp40/results/raw/` on [gpu-host] (kept for the campaign window).

Driver note (honest record): the first card run (18:32Z) produced the
same measurements but its verdict block consumed a units bug (GB/s
computed as B/ns × 1e-9 instead of B/ns ≡ GB/s), printing
"NOGO_SLOW_ARM" on a 5.5e-7 GB/s figure. The raw per-round p50s and
ratios were unaffected; the bug was fixed, committed
(run_headp40.py, 2026-11-27), and the experiment was re-run from
scratch on the same card state — the numbers above are from the
re-run (results.json 583ab88b…). No verdict was taken from run 1.
