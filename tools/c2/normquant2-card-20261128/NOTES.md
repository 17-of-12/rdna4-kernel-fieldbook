# normquant2-card-20261128 — the reopened normquant window

## What this window is

The 2026-11-28 normquant window (`normquant-card-20261128`) STOPped on its
pre-registered tripwire: the measured pair-chain saving (median 392.8 µs over
3 interleaved pairs, 5,325,568 B of captures, **zero byte flips** in both
arms on real card data) exceeded the pre-registered bound
(256 × 0.67 µs = 170.9 µs). The decomposition showed the bound was wrong,
not the variant: the saving is **161 µs of exposed queue gap** (0.63
µs/launch — inside the ledger's own 0.54–0.71 µs/launch band) **plus 231 µs
of per-removed-launch device fixed cost** that fusing removes (base pair
device work 3,130.5 ns vs fused 2,202.3 ns per pair, same-run profile), and
the old bound priced only the first term.

Trap 20: the old rule was never amended. This is a **new pre-registration**
(`rules.json`, committed before the first card invocation of this window)
with the bound re-derived as the physical model
`removed_launches × (queue_gap + per_kernel_fixed_cost)`:

| term | value | basis |
|---|---|---|
| removed launches (chain) | 256 | the N=256 pair chain |
| removed launches (per decode step) | 152 | `llm_advance` pair sites |
| queue gap | 0.71 µs | top of the measured band (sconv card 540–707 ns; this family 630 ns) |
| per-kernel fixed cost | 914.53 ns | 2026-11-28 card profile: median (base pair − fused) device work over all 15 matched (pair, replay) samples = 234,120/256 ns |
| **bound (chain)** | **415,880 ns** | 256 × (710 + 914.53125) |
| **bound (per step)** | **246,928.75 ns** | 152 × (710 + 914.53125) |

Consistency check (pre-registered in rules.json): the 2026-11-28 window's
own per-pair savings (392,760 / 415,280 / 392,280 ns; median 392,760) are
**all** under 415,880 — the worst pair at 99.86% of the bound. The model
explains that window's data.

Everything else is unchanged in spirit: the accept rule (ratio < 0.90 on ≥2
of 3 pairs, same sign, bracket ≤ 0.02), the equivalence gates (bit-exact
full walk + 8-pair gate, re-verified on the live base; G2a byte-identical
greedy stream — the pre-registered executable substitute for the absent
service-logits readback, now the *letter* of this window's gate rather than
a post-hoc deviation), the protocol (service stopped for the phase, clock
gate, A1/B/A2 interleaving, 5 replays).

One change in the tripwire's *statistic*: the bound applies to the **median
over the 3 pairs** (pre-registered), because one pair can sample the gap at
the top of the band while its per-kernel work stays in the model (exactly
what the old p11 did); a median above the bound means two of three
interleaved pairs are above the physical ceiling. Per-pair over-bound flags
are recorded, not gating. The 200-step secondary is recorded + flagged, not
a veto (its prefill variance ~100 ms exceeds the run-level bound ~57 ms —
the 2026-11-28 data itself shows this: 110 ms/run there).

## Status (final, 2026-11-28)

**Card: WIN. Deployment gate: not met — NOT deployed.** Full record in
`RESULTS.md`. Pair chain on the live card: median ratio 0.6577 (3/3 pairs
< 0.90, all minus, brackets ≤ 0.02) and median saving 381,800 ns ≤ the
re-derived 415,880 ns bound (91.8%; no tripwire — the saving is inside the
physical model, 256 × 1.4914 µs per removed launch). Equivalence: G1 full
walk 0 differing bytes across 5,325,568 B; 8-pair gate 0 differing bytes;
G2a byte-identical greedy stream. Pre-deploy soak: ctrl 127.12 / 130.26,
pre 125.93 / 124.46, floor 124.5776 → pre-2 missed by 0.094%; per the
pre-registered rule, no deploy (production never left 9a074ca9). The
pre-vs-ctrl service-level delta (−2.7% here, −1.6% in the swas32 window,
model predicts +0.7%) is filed as an investigation for decomposition before
the next fusion candidate is gated on it.

## Candidate provenance

`make_norm_q8.py` (text-exact, fail-closed, pinned to the deployed program)
applied this window to a freshly fetched, byte-verified live `9a074ca9…`
→ `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`
(5,849,037 B, 304 pairs fused) — byte-identical to the staged candidate the
2026-11-28 window measured.

## Ladder

1. `setup_nqwin2.sh` ([gpu-host]): scratch package `NORMQ8` (hardlinked from
   production, ONLY `program/llm.loom` swapped), deploy doc, sha-pinned soak
   tools. Production read-only, hash-verified after.
2. `window-nq2.sh --drykill` / `--dryfail` ([gpu-host]): trap-29 proofs by
   killing a dry run — the driver stops the service, writes STOPPED.flag,
   then dies (SIGTERM to its own PID / deliberate `false`); the INT/TERM /
   ERR backstop must restore the service, undrain, and verify a real
   completion before the driver exits 3.
3. `window-nq2.sh --phase-eq` → G1 full walk + 8-pair gate (service stopped
   for the phase).
4. `window-nq2.sh --phase-g2a` → service-level greedy stream (program swap,
   verified restore) + 200-step secondary.
5. `window-nq2.sh --phase-t` → pair-chain A/B/A (bound read from
   `rules.json` at runtime).
6. `analyze_nq2.py` → verdict from `rules.json` only (WIN/NEUTRAL/LOSS/STOP;
   it also verifies the timing run used this exact rules.json by sha).
7. On WIN: `predeploy_nq2.sh` → ctrl-1/2 on live, pre-1/2 on the variant
   drop-in (scratch package), production restored + hash-verified; gate
   `pre-r >= 0.98 × min(ctrl)`.
8. Gate met: `deploy_nq2.sh` → §1 clause: backup + sidecar, `.new`+`mv`,
   restart, verify, sanity-32k, postsoak-1/2; **keep rule** (pre-registered):
   both postsoaks ≥ a_floor, no new page faults, all healths; any miss →
   immediate hash-verified rollback.

## Files

| file | role |
|---|---|
| `rules.json` | the pre-registration (this window's only source of verdict rules) |
| `analyze_nq2.py` | verdict from rules.json + results; rules-sha integrity check |
| `run_timing_nq2.py` | timing phase; tripwire bound loaded from rules.json |
| `window-nq2.sh` | [gpu-host] driver: pre-gates, drykill/dryfail proofs, E/G2a/T, ERR+INT/TERM backstop |
| `setup_nqwin2.sh` | [gpu-host] one-shot: scratch package, deploy doc, pinned tools |
| `predeploy_nq2.sh` | same-session live floor (ctrl then pre on variant drop-in) |
| `deploy_nq2.sh` | §1 deployment clause + post-deploy soak + keep rule + rollback |
| `measure_span.py`, `run_eq_nq.py`, `run_service_level.py` | byte-identical copies of the 2026-11-28 window's verified phase runners (sha-checked against the old window at copy time) |
