# NORMQUANT card window — 2026-11-28 — RESULT: STOP (TRIPWIRE), NOT DEPLOYED

Variant `113c95b7…` (normquant, 5,849,037 B) on live base `9a074ca9…`
(5,872,660 B, deployed 2026-11-28T02:53Z). Pre-registered rules: `rules.json`
(sha `b2ca2778…`-era file, written 2026-11-28T14:30Z before any card
invocation). Analyzer: `analyze_nq.py` (strict, no post-hoc adjustment).

## Equivalence (on-card, GPU 1, service drained+stopped)

**G1 (full-walk bit-exactness): PASS.** Both arms ran their own full model
walk (base 1739 launches, cand 1587; 459 capture sites each: all 152
norm+quant pair sites' h/xq rows + solo captures + logits) on identical
inputs (real 17.4 GB packed weights, card-captured state). The two arms'
capbuf captures are **byte-identical: 0 differing bytes across 5,325,568 B**.
Dump sha256 (both arms): `75b5a90501b86c5c41cdd427e21799b84f7f835c58fcc75abf9fa507aa33771e`.
918 recovered caps, per-file shas in `results/caps_manifest.json`.

**8-pair gate: PASS.** The pre-registered 8 sample pairs
(0, 1, 11, 12, 43, 44, 80, 144) × (h 9216 B + xq 4608 B): 0 byte flips —
a strict subset of G1, checked explicitly on the recovered files.

**G2a (service level): PASS (substitute).** The installed adapter exposes no
logits readback (probed), so final-logits byte-identity is evidenced at
module level by G1's logits capture (all steps, byte-exact) and at service
level by the deterministic greedy token stream: control vs candidate —
`stream_byte_identical: true`, `usage_identical: true`,
`finished_naturally: true`, thinking bytes included. Secondary metric
(200-step median step, includes prefill of the ~124,434-token filler):
control 4.19 s, candidate 4.08 s. This is a deviation from the letter of the
pre-registration; the analyzer flags HOLD-PENDING-HUMAN on a WIN. Moot here
(STOP, see below).

## Timing (on-card, service drained+stopped, warmup clock peak 3298 MHz ≥ 2095)

Verdict metric: pair-chain span, N=256 consecutive pair dispatches at the
t==1 geometry, real card-captured rows + package weights, 3 pairs ×
(A1, B, A2) × 5 replays (canonical run: timing5; a first full run, t4,
gave the same numbers).

| pair | A1 (µs) | B (µs) | A2 (µs) | ctl (µs) | ratio | saving (µs) | bracket |
|------|---------|--------|---------|----------|-------|-------------|---------|
| p0   | 1129.08 | 726.32 | 1119.08 | 1119.08 | 0.6490 | 392.76 | 0.00886 |
| p11  | 1155.20 | 739.92 | 1174.60 | 1155.20 | 0.6405 | 415.28 | 0.01679 |
| p144 | 1118.32 | 726.04 | 1125.28 | 1118.32 | 0.6492 | 392.28 | 0.00622 |

**accept_rule: MET** — ratio < 0.90 on 3/3 pairs (need 2), same sign (all
faster), all control brackets ≤ 0.02. Median ratio 0.6490.

**TRIPWIRE: FIRED.** Pre-registered: "the pair-chain span improving by more
than 256 × 0.67 us = 170.9 us … means something else changed — STOP and
investigate; do not deploy." Measured savings 392–415 µs ≈ 2.4× the bound.

### Investigation (why the saving exceeds the tripwire model)

Per-kernel device work from the profile aggregates (timing5, r1 replays):

| arm | work per 256 pairs | per dispatch |
|-----|--------------------|--------------|
| A (norm+quant) | norm 470,520 ns + quant 325,000 ns = 795,520 ns (512 dispatches) | norm 1838 ns, quant 1270 ns |
| B (fused) | 564,280 ns (256 dispatches) | 2204 ns |

Decomposition of the measured 392.8 µs saving (p0):

- **exposed queue-gap component**: A's span (1119.1 µs) − A's work
  (795.5 µs) = 323.6 µs of inter-dispatch gap over 512 dispatches =
  **0.63 µs/launch — inside the ledger's 0.54–0.71 µs/launch range** the
  tripwire was built from. Removing 256 of those launches accounts for
  256 × 0.63 = **161 µs** (just under the 170.9 µs bound).
- **per-kernel device fixed-cost component**: the fused kernel's work per
  pair (2204 ns) is LESS than the pair's work (3108 ns) by ~0.90 µs/pair
  (231 µs over 256 pairs). The fused kernel pays ONE kernel's device-side
  fixed cost (wavefront dispatch, load-store setup, epilogue) instead of
  two, and skips the h global round-trip (9 KB write by norm + 9 KB read by
  quant). It does NOT skip arithmetic: G1 proved its h and xq outputs
  byte-identical at all 152 sites on real card data, and its per-dispatch
  work (2204 ns) sits exactly where "norm fixed + norm work + quant work,
  no quant fixed" predicts (between norm alone, 1838 ns, and norm+quant,
  3108 ns).

So nothing "else" changed: the candidate does the same work bit-exactly,
and the t==1 pair chain is so small that each kernel's device fixed cost
(~0.9 µs/pair, measured) dominates its compute — a component the tripwire's
`launches × 0.67 µs` model did not include. The bound was calibrated on
longer (t=16, GEMM-adjacent) chains where per-launch cost ≈ queue gap.

## Verdict (pre-registered, analyzer-computed)

**STOP — tripwire: measured saving exceeds the removed-launch cost bound.**
Deploy: **NO**. Production continues on `9a074ca9…`; the service was
restored after each phase and verified (completion probe ok) throughout.

The window's evidence is otherwise clean and unusually strong: the variant
is bit-exact across the entire model walk on real card data and ~35% faster
on the verdict metric. If the window is reopened, the tripwire model needs
re-baselining to `removed_launches × (queue_gap + per_kernel_fixed_cost)`
with the fixed cost measured at t==1 (this window measured ~0.9 µs/pair on
card), not `removed_launches × 0.67 µs`.

## Window mechanics (recorded, for future windows)

- The installed HAL testbench runs NO VM (command) scenario whose compare
  subject is another command ("VM scenario profile requires a semantic
  function subject", testbench.c:880 — fires even without --profile).
  G1 was therefore run as two single-arm modules (command + no-op semantic
  function oracle, trivial input-passthrough expect, capbuf dumped via
  `file.write.npy` in the compare body) with the byte-diff on the host.
- `check.file.write.npy` dumps are genuine npy files (128 B header) —
  `np.load`, not raw reads.
- `check.file.read.npy` relative paths resolve against the MODULE's
  directory (not `--file-output-root`); write dumps resolve against
  `--file-output-root` under `scenario-<name>/configuration-0/trial-0-0/
  {actual,expected}/`.
- Scenario-dialect benchmark rows carry no per-launch list (`launches:
  null`) and no compile rows; the validator (`measure_span.validate_chain`)
  gates the dispatch count via `measurement.physical_dispatches_per_batch`
  and per-function profile aggregates (`row_type 1` sample counts +
  `dispatch_timing.valid_sample_count`); the launch ORDER is the
  hash-pinned command's source order. The tool TRUNCATES per-dispatch
  detail rows (`detail_rows_truncated: true` — 512-launch chain → 29
  detail rows), so per-dispatch order is not profile-observable at length.
- Sample verdicts live under `trial_result` (not top-level) in sample rows;
  `--scenario-correctness=true` is required for scenario correctness rows.
