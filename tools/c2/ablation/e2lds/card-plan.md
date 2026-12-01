# E2 card plan — price the budget variant on the card (NOT RUN)

Companion to `NOTES.md`. Pre-registered: every rule below is fixed before the
first timed dispatch. Do not edit after seeing numbers.

## Why this card exists

The emulator census (`records/census.json`) shows the `e2lds` variant is
timing-inert *in the instruction stream* (zero delta in every counter) and
cannot move the 2,048-token prefill amplification (a query-block-partition
property, not an LDS property). The card answers the one thing the emulator
cannot: **does the 2× LDS budget (18,944 -> 37,888 B, SDK residency tier
5 -> 3) cost anything on real gfx1201 silicon, given the wave-slot
back-of-envelope says both variants may already be 1 WG/CU there?**
A flat card result closes E2's card window (no bankable value in the
budget-only variant); a regression result prices the 32–44 KB band.

## What is timed

Convention: RESULTS.md §13 harness — p50 ns per launch, quiet card, service
stopped, `dispatch_complete`, batch 64 per replay.

| pair | kernel | shape | role |
|---|---|---|---|
| A | `g_ink_attention_flash2_partial_rdna4` | t=2048 identity prefill (16-query blocks, the acceptance shape) | target: prefill, the 32.5×-family number's partial fraction |
| B | `g_ink_attention_flash2_partial_swa_rdna4` | t=2048, 128-key SWA window (swa-z128 convention) | target: windowed prefill path |
| C | `g_ink_attention_flash2_ts2_rdna4` | t=2048 identity prefill + t=16 decode row | control: kernel is byte-identical in the variant (decoy, verified by the 4-line program diff) |

Replays: **5 per pair (driver + 4 repeats) × 3 pairs = 15 (pair, replay)
runs.** Inputs are the byte-pinned census fixtures (t=2048 shape) plus the
swa-z128 span convention for pair B; record the input sha256 in the card
notes. Same fixture for base and var in each pair; no re-randomisation between
arms.

## Controls

1. pi-dispatch service stopped; no other GPU work; 60 s quiet before each
   replay; card temperature logged at start/end of the card.
2. Pair C is the noise floor: its base-vs-var delta *is* harness noise,
   because the kernel bits are identical between arms.
3. One program file per arm (base `llm.fullc2304.loom` sha `9bcdfe18…`,
   var `llm.e2lds.loom` sha `44add942…`); kernels A/B are the only changed
   code. Compile both arms ahead of time; verify each HSACO's
   `group_segment_fixed_size` (18,944 base / 37,888 var for A and B;
   18,944 both arms for C) before any timed run.
4. Decode regression (acceptance #2) is the t=16 ts2 row in pair C, reported
   separately from the prefill rows.

## Pre-registered decision rules

Let d(P) = (var − base) / base on p50 ns for pair P.

- **Noise floor** NF = |d(C-prefill)| (max across the 4 repeat replays).
- A pair is **moved** iff |d| > max(2·NF, 2 %). (2 % matches the campaign's
  5 %-gate spirit at the pair level; 2·NF adapts to measured noise.)
- **R1 (expected):** |d(A)|, |d(B)|, |d(C)| all within the gate → the budget
  change is timing-inert on the card; E2 card window closes as "budget-only
  variant has no bankable gain; a re-tile that actually uses the headroom is
  a different, partition-adjacent change and needs its own plan".
- **R2 (not expected — census says flat):** any of A/B *faster* beyond the
  gate → record as a census violation; the instruction streams are identical,
  so the only mechanism would be scheduler/LDS-bank effects; investigate
  before believing it.
- **R3 (possible):** any of A/B *slower* beyond the gate → the SDK tier-5->3
  step is real on silicon; report the per-percent-of-LDS price and note that
  the base has only 2,561 B of headroom to the next tier cliff (21,505 B),
  i.e. *no* budget in the 32–44 KB band avoids the tier drop.
- **Decode gate (acceptance #2):** |d(C-decode)| must be within the gate,
  independently of R1–R3.

## Expected gain class

**Flat (0.0 % ± noise)** on all three pairs, pre-registered from the census
(zero-delta instruction streams) and the §13 convention. The card's value is
the *negative* result with a measured noise floor: it converts E2's verdict
from "the census says inert" to "the card says inert", and R3 has a pre-fixed
meaning if it fires.

## Effort

~2–3 h end-to-end: fixture generation (reuses the census generator + swa-z128
span code), two program compiles, 15 (pair, replay) runs of batch-64 dispatch
(t=2048 dispatch ≈ 1.3 ms per RESULTS §13, so the timed portion is minutes),
quiet-card discipline dominates the wall time.
