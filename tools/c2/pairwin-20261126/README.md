# Pair window 2026-11-26 — bundle (B) vs deployed (A), 16 adjacent pairs

Redesign of the same-day batch window, which was **void** under its own
pre-registered rule: two A null runs differed by 2.5%, A drifted 6% across the
session, and the reported "+3.3%" was a ratio of per-arm means, not the
pre-registered statistic (AGENTS.md traps 20/21; `kernel-autotune/RESULTS.md`
§33; `batch-20261126/README.md` correction banner).

This protocol, the driver (`run_pair_window.sh`) and the analyzer
(`analyze_pairs.py`) were all written **before** the first run of the window.
The analyzer is frozen for the window; the decision is its output, pasted
verbatim into the report. Never a mean of means.

## Arms

| arm | what | program sha256 |
|---|---|---|
| **A** | deployed | `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2`, 6,054,850 B (production service) |
| **B** | bundle (5 changes) | `8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478`, 5,812,011 B (regenerated with `reproduce_program.sh bundle`, hash-verified; scratch package `batch-20261126/pkgs/B`, deploy doc `docs/B-deploy.json` sha `87d29834…`) |

C and D are not in this window. D is already known neutral (RESULTS.md §33,
W1+W2); C is folded in only if B clears.

## Workload

`c4_ladder.py` (sha `af3cfadb…`, patched 2026-11-27): 4 concurrent sessions,
depth target 184000 (the tokenizer compresses the repetitive filler; the last
window actually reached **124,431–124,436 prompt tokens** — the actual depth is
recorded per run and quoted in the report), **64 decode tokens**,
`--temperature 1.0` (the script's default; 0 refused), unique salt per run,
and the harness REFUSES any run with non-zero `cached_tokens`
(PREFIX_CACHE_REFUSED, exit 1 → driver halt → production restore).

## Order (contiguous, no rotation)

```
A1 B1 A2 B2 A3 B3 A4 B4 An1 | A5 B5 A6 B6 A7 B7 A8 B8 An2 |
A9 B9 A10 B10 A11 B11 A12 B12 An3 | A13 B13 A14 B14 A15 B15 A16 B16 An4
```

16 adjacent pairs, 36 runs. Nulls An1–An4 are extra A runs after pairs 4, 8,
12, 16. Every A slot starts from a freshly restarted, empty-pool production
service: A1 (drain + restart), A5/A9/A13 (restart, following a null), all
other A slots via `serve-variant.sh restore` (which re-verifies the saved
drop-in sha, the program sha, capacity, and a real completion). Every B slot
is a `serve-variant.sh deploy` of the scratch package (program sha +
completion + capacity verified on deploy). Final state: one more `restore`.

## Statistic (pre-registered)

Per run (all four sessions), from the c4 summary:

- `R_dec` = sum of per-session `tok_s` — **decode-only** 4-stream tok/s
- `R_all` = sum of per-session `all_tok_s` — all-in 4-stream tok/s (incl. TTFT)
- `S = 4000 / R` — seconds to decode 4000 tokens at that rate

- **PRIMARY** (the decision uses this): `rho_i = S_dec(A_i) / S_dec(B_i)`, i = 1..16
- **SECONDARY** (reported only): `rho_all_i = S_all(A_i) / S_all(B_i)`
- **NULLS**: `rho_null_j = S_dec(An_j) / S_dec(A_{4j})`, j = 1..4 (each null
  against the A run of the pair it follows); report the four values, their
  mean and sample SD (n−1).

Decode-only is primary because the ~100 s prefill (two ~96 s/~195 s scheduler
waves) dominates the variance of the all-in number.

## Decision (pre-registered, primary statistic only)

- **SHIP B** if mean(rho) ≥ 1.015 **and** count(rho > 1) ≥ 12 **and** null SD ≤ 0.025
- **REJECT B** if mean(rho) ≤ 0.995 **or** count(rho < 0.99) ≥ 5
- otherwise **UNRESOLVED** — report with the arithmetic; do not deploy.

The clauses are mutually exclusive at n = 16 (count > 1 ≥ 12 implies count
< 0.99 ≤ 4, and the mean conditions are disjoint). If the hard cap stops the
window at n < 16, the rule is applied literally to the pairs on hand and the
verdict is flagged **UNDERPOWERED** (a window that stops before pair 12 can
therefore never ship, by construction).

## Cost and hard cap

~160–210 s per c4 run (measured last window: 203.6 s) + ~20 s per transition;
36 runs + ~37 restarts ≈ 135–145 min. **Hard cap 180 min** from driver start
with a 10 min stop buffer: after each completed pair the driver projects
completion (elapsed + remaining runs × measured mean run wall + remaining
transitions × 30 s) and, if the projection exceeds cap − buffer, stops after
that pair, restores, and writes `cap_stop.json`.

## Verification checklist (per task)

Preflight (refuse on any mismatch): unit active; drop-in sha == backup sha ==
pinned `1b75de71…` (+ sidecar); deployed program sha/size; A doc sha;
`/v1/models` id `inkling-fp8-4x192k`; `capacity_tokens` 1,835,008 (28 GiB
pool, `/logz/stream` `text_memory`); mclk pinned level 5 (1258 MHz); B
program sha + B doc sha + B doc `model.path`; c4/serve-variant shas;
`serve-variant.sh selftest` PASS; one real completion. GPU page-fault
baseline recorded.

Restore evidence (final): `serve-variant.sh restore` output (backup sha
verified, drop-in installed, program sha `3037bff8…`, context capacity
196608, completion), then `/v1/models`, `capacity_tokens`, program sha/size,
drop-in sha, one real completion. Card GPU 1 only.

## Reproduce

```
./tools/c2/reproduce_program.sh tmp/reproduce bundle      # arm B, sha 8d6a44e7…
python3 tools/c2/pairwin-20261126/analyze_pairs.py --selftest
# on [gpu-host]: preflight_pair_window.sh, then nohup run_pair_window.sh
python3 tools/c2/pairwin-20261126/analyze_pairs.py <runs_dir>   # the decision
```
