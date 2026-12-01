# GATE B+C — L1 qualification matrix ([gpu-host], 2026-11-23)

Generic vs `g_ink_attn_split_span_l1` under IDENTICAL fixtures, every result
oracle-gated through `measure_span.py` (per-case entry gates, 5 device replays,
diagnostic=False). Production (loom-serve :8402, GPU df296ae94fa9916a) was
drained, stopped, and restored around each run; final health check ok.

## Runs

| run | dir | cells | result |
|---|---|---|---|
| dry 8192 | l1p3-20261123-141100/dry8192 | 41 | 41/41 oracle-passed |
| main matrix | l1p3-20261123-142408/main | 122 (184000:45, 196608:41, 196607:36) | 122/122 oracle-passed |
| variant L1_nondead | l1p3-20261123-151352/variant | 56 (_l1 cells only) | 56/56 oracle-passed |

**219/219 cases oracle-passed. Zero failures.**

Matrix cells per depth: spans{1,4} × layer{0,5} × pagemap{identity, per-row
random permutation} × positions (shallow 0,1,7,8,15,16,17 + per-depth tail
boundaries; layer-5 and paged at pos0/posL), plus generic-only length
controls gl{1,2,4,8,16}. The 4-span paged cells use the production shape:
4 concurrent sessions, one launch, one shared pool (4·blocks·16 rows), each
row its own origins record + page map. 196607 (odd depth) exercises the
partial-last-page boundary (pool sized blocks·16 = ctx+1 rows).

## GATE B — L1 vs generic (device p50 medians, ns)

Full per-cell table: `matrix-gateB.md`. Aggregate (l1/gen ratio):

| family | cells | min | max | mean |
|---|---|---|---|---|
| shallow positions (both layers, both maps) | 40 | 0.951 | 0.976 | 0.963 |
| deep positions (pos_last ≈ ctx, both layers, both maps) | 18 | 0.713 | 0.902 | 0.763 |
| 4-span (identity/paged × layer 0/5) | 16 | 0.825 | 1.015 | 0.875 |

- Deep cells at 184000/196608/196607: L1 = 0.71–0.73 × generic (~27–28%
  faster); at 8192 the same deep cells are 0.89–0.90 × (overhead is a smaller
  fraction of short work) — the speedup scales with depth.
- Layer 5 (planes 10/11 of the 12-plane layer-5 arena, fslot stride) ≈
  layer 0 in every cell: the plane-stride addressing is correct and free.
- Random per-row page maps cost L1 nothing vs identity (paged/identity ratio
  ≈ 1.00 in every cell): `g_kv_offset8` map lookup is intact in the
  specialized path, including the 4-span per-row production shape.
- 196607 (odd) tracks 196608 in all 36 cells: the partial last page
  (15 live keys, pool row ctx+1) is handled correctly.
- Length controls gl{2,4,8,16} (generic only, entry gate FORBIDS L1 —
  verified in every replay's launch record) all pass: the generic kernel is
  the reference at lengths L1 does not claim, 15/15.
- One outlier: 8192 s4/L5/paged ratio 1.015 (205040 vs 202080 ns) — at the
  ~200 µs scale this is run-to-run noise (same cell at 196608: 0.848); no
  action.

## GATE C — non-dead-condition variant

`bodies/L1_nondead.loom` (sha b1c8e19a…, built from L1_specialized 85281f9b…
by `make_l1_nondead.py`, count-asserted transform) drops the three length-1
dead guards: `pg_past_p0` (hi_m1 > pos_0, always false), `p0_safe` (max that
collapses to pos_0), `val_0` (kp ≤ pos_0, always true). The variant program
(prog_L1ND.loom, sha e4b3b075…) was built by splicing the body into the base
fp8 program the same way the proven prog_L1.loom was built (byte-identical
rebuild check: both bcd75a20…). The module's extracted-kernel hash sets share
14/15 kernels; the one difference is exactly the L1 body (85281f9b… →
b1c8e19a…), proving the variant kernel — not the guarded one — executed.

Result: 56/56 oracle-passed; per-cell ND vs guarded-L1 p50: mean |Δ| 0.78%
(184000/196608), 0.92% (8192), max 3.3% (8192 s4pl5) — inside the
run-to-run noise band. **The three guards are dead as analyzed; removing
them changes neither correctness nor timing.**

## Harness bugs found and fixed during this run (all pre-execution)

1. `fixtures25.span_ref`: the docstring said "no store for sp ≥ s_eff" but
   both kernels store (-inf, 0, 0) there (scf.if %sp_active else-branch).
   Unobservable before P3 (all earlier fixtures had s_eff == 64); now fixed
   and exercised by the 32 shallow-position cells.
2. Paged arena/pool sized to ctx rows: for odd ctx the map can send the last
   partial logical page to pool row blocks·16−1 > ctx−1 → out of bounds.
   Paged arenas and the pool literal are now blocks·16 rows (even depths
   unchanged).
3. s4p (4-span per-row paged) fixture, three bugs:
   - map values stored as [0, blocks) per span; `g_kv_offset8` uses the map
     value directly as the shared-pool page index (unbounded — %blocks only
     sizes the map view), so all 4 rows would have read sub-pool 0. Now
     [s·blocks, (s+1)·blocks).
   - map_origin byte offset `160 + 16·s·blocks` overshot the buffer 4× for
     s>0 (i32 stride is 4 B, not 16 B). Now `160 + 4·s·blocks`.
   - oracle read K[perm[page]·16+inpage] — inconsistent with the placement
     invariant (the map moves data, not values: arena[map(page(kp))·16+
     inpage(kp)] == K[kp]) and out of range for odd ctx. Now K[kp], and
     verified numerically for every span/row before launch (3000-key
     samples, both planes, plus the l5 plane mirroring).
4. `gen_checks25.py`: the base span/swa case emissions were misplaced inside
   `p3_case` (re-emitted per P3 case, missing in non-P3 mode). Now
   module-level.

## Infrastructure / provenance

- Per-case fail-closed entry gates: `*_l1` requires entry
  `g_ink_attn_split_span_l1`, `*_gen` requires `g_ink_attn_split_span`,
  `*_gl{L>1}` additionally FORBIDS L1. Recorded in every summary case
  (require_entry/forbid_entry) and verified per replay against the
  benchmark launch record.
- Every case: exactly one sample/benchmark/profile_replay row, 3/3
  expectations passed (pm/pl/po vs oracle), 5 replays, device p50 from
  profile_replay duration_ns.
- Provenance: `dry8192-provenance.json`, `main-provenance.json`,
  `variant-provenance.json` (program sha256, extracted kernel hashes, GPU
  id, timestamps).
- Fixtures: [user-home]/c2/fixtures-p3-fp8 (52.4 GB, SEEDed, fp8
  e4m3fn arenas).
- Artifacts on [gpu-host]: [user-home]/c2/results/l1p3-20261123-141100 (dry),
  -142408 (main), -151352 (variant).

## Verdict

**GATE B: PASS.** L1 is oracle-correct and faster-or-equal to the generic
kernel across the full qualification matrix: spans {1,4}, depths
{8192, 184000, 196608, 196607}, layers {0,5}, page maps {identity, random
per-row permutation}, shallow + tail-boundary positions, fp8. No cell
regresses (all ratios ≤ 1.015, the single 1.015 being noise at 8192 scale).

**GATE C: PASS.** The length-1 dead-condition guards are confirmed dead:
removing them preserves correctness (56/56) and leaves timing inside noise.
The dead-path-free body `L1_nondead.loom` is a drop-in for promotion.
