# Four-deep production-shape measurement — L1 vs generic ([gpu-host], 2026-11-23)

Why this run exists: the published "13–17% at production shape" headline
measured the s4/s4p 4-span fixtures, whose starts are `[0, 16, ctx-17,
ctx-1]` — a MIXED-depth workload (2 of 4 spans shallow: depths 1 and 17) —
and whose four rows are all copied from the same KV arena, so a kernel
reading another row's KV would still match the oracle. This run fixes both
problems and re-measures generic vs `g_ink_attn_split_span_l1` under
identical fixtures, oracle-gated through `measure_span.py` (per-case entry
gates, triple binding compile+benchmark+profile per replay, 5 device
replays, diagnostic=False).

## Fixtures (all new, added incrementally — existing 49 GB dir byte-identical)

| family | starts | K/V | q/r | oracle | what it tests |
|---|---|---|---|---|---|
| `s4` / `s4p` (existing) | [0, 16, ctx-17, ctx-1] | shared arena | shared rows | per-row | mixed depth (kept for continuity) |
| `s4deep` | [ctx-1]×4 | shared arena | shared rows | per-row | four agents all at full depth |
| `s4deepd` | 4 distinct positions in the final 16-position page | shared arena | shared rows | per-row | deep, but not all the same decode position |
| `s4deepp` | [ctx-1]×4 over the per-row paged pool (s4p's permutations) | shared arena | shared rows | per-row | deep + production per-row page maps |
| `s4deepx` | [ctx-1]×4 | **per-row independent K/V** (own sub-pool values, side-seeded) | **per-row q/r rows** | per-row, over its own K/V | **row isolation**: a kernel reading another row's KV must fail |
| `s4deepx_swap_l1` | same as s4deepx, rows 0/1 page maps **swapped** vs the oracle | as s4deepx | as s4deepx | s4deepx's (correct) | **negative control**: the oracle MUST reject |

Fixture invariants verified at 8192/184000/196608 (scripted checks):
identity-map and distinct-start values, swap = exactly rows 0/1 map blocks
exchanged (rows 2/3 and headers untouched), s4deepx placement invariant
(3000 sampled keys/row/plane decode to the exact per-row values), oracle
rows pairwise distinct and nonzero, existing fixture files byte-identical
after the incremental add (SHA-256).

## Runs

| run | dir | cells | result |
|---|---|---|---|
| dry 8192 | s4deep-20261123-163450/dry8192 | 9 (8 timing + swap control) | 8/8 oracle-passed, control rejected as required |
| main | s4deep-20261123-164829/main | 30 (15 × {184000, 196608}) | 28/28 timing oracle-passed, 2/2 controls rejected as required |

Production (loom-serve-gfx12, GPU df296ae94fa9916a) drained, stopped and
restored around each run; final health check ok (completion probe 200,
admission open). Program: prog_L1.loom sha256 36df971c7c6a…, fp8
(e4m3_refs 162). Entry gates: `*_l1` requires `g_ink_attn_split_span_l1`,
`*_gen` requires the generic; every replay's launch record, compile entry
and profiled function_name all agree (triple binding in
`summary.json → cases.*.replays.*`).

## Negative controls — row isolation IS being tested

`p3_{184000,196608}_s4deepx_swap_l1` (rows 0/1 page maps swapped relative
to their oracles): the oracle **rejected** the case in both depths —
`failure_count=3 of 3` (all three output tensors mismatch, element-level
diagnostics in the replay JSONL), entry `g_ink_attn_split_span_l1`, profiled
replay correctly skipped. If the isolation were not being tested, the
oracle would have accepted the swapped maps and the harness fails loudly
instead of reporting a pass. Same result at 8192 in the dry run.

## Results — device p50 per dispatch (medians of 5 replays, ms)

| family | 184000 L1 | 184000 gen | saving | 196608 L1 | 196608 gen | saving |
|---|---|---|---|---|---|---|
| s4 (mixed, published) | 4.001 | 4.771 | 16.2% | 4.246 | 4.985 | 14.8% |
| s4p (paged, published) | 4.084 | 4.908 | 16.8% | 4.396 | 5.213 | 15.7% |
| s4deep | 5.572 | 7.806 | **28.6%** | 5.914 | 7.939 | **25.5%** |
| s4deepd | 5.737 | 7.595 | 24.5% | 5.847 | 8.011 | 27.0% |
| s4deepp (paged) | 5.634 | 8.021 | **29.8%** | 6.092 | 8.482 | **28.2%** |
| s4deepx (row-isolated) | 5.686 | 8.037 | **29.3%** | 6.004 | 8.452 | **29.0%** |
| pos last (1-span ref) | 1.804 | 2.466 | 26.8% | 1.907 | 2.592 | 26.4% |

Full per-replay table: `main/driver.log` ("device p50 per dispatch");
per-replay medians/entries: `main/summary.json`.

### Reading

- **The headline was under-stated, not wrong in direction.** The published
  13–17% (s4/s4p mixed depth: 16.2/16.8% at 184000, 14.8/15.7% at 196608 —
  reproduced here on the same fixtures) describes a workload where two of
  the four spans are trivially shallow. When all four agents are at full
  depth — the actual four-concurrent-agent production shape — L1 saves
  **25–30%** (identity 25.5–28.6%, paged 28.2–29.8%, row-isolated 29.0–29.3%),
  and the single-span deep reference agrees (26.4–26.8%).
- **Correctness under row isolation:** s4deepx (per-row independent K/V +
  per-row q/r, own oracle per row) passes for BOTH kernels at both depths —
  each kernel reads exactly its own row's KV. The swap control proves the
  oracle has the teeth to catch a row-mixing kernel.
- **Per-row page maps cost nothing to L1** (s4deepp ≈ s4deep: 5.63 vs 5.57
  @184000, 6.09 vs 5.91 @196608), and the deep positions being distinct
  (s4deepd) vs identical (s4deep) changes nothing within noise.
- The generic kernel's absolute time grows with the number of full-depth
  rows (4.8 → 8.0 ms going from mixed to all-deep at 184000), while L1
  grows far less (4.0 → 5.6 ms) — the gap between the kernels is itself a
  property of the workload shape.
- One soft spot: `p3_196608_s4p_gen` replays scatter 5.1–6.1 ms (median
  5.213) — run-to-run variance on that cell, not a correctness issue
  (oracle passed all 5 replays); same family at 184000 is tight
  (4.8–5.0 after one 5.75 outlier).

## Evidence (P1-6)

`s4deep-20261123.tar.gz` + `.sha256` (417 files, 1.49 MB): every replay
JSONL (run/plan/device/compile/sample/benchmark/profile_replay/summary
rows) and its benchmark log for all 39 case-replay pairs across dry+main,
the generated check module and built module per run, build/gen/driver logs,
provenance.json and summary.json per run. Manifest verified: 417/417 OK.
An outside reviewer can re-verify entry identity, oracle expectations
(including the negative-control failures) and device timings for every case
without a GPU:

```
tar -xzf s4deep-20261123.tar.gz && sha256sum -c s4deep-20261123.sha256
```
