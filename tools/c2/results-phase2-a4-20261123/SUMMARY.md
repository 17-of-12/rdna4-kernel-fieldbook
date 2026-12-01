# Phase 2: load-scheduling hypothesis (A) + independent softmax accumulators (B) — results

Date: 2026-11-23 · Host: [gpu-host] (192.168.4.15) · GPU: Radeon AI PRO R9700 (gfx1201)
Model: inkling-fp8-4x192k (Loom, fp8 e4m3 KV) · Raw results:
`[user-home]/c2/results/phase2-a4-20261123-204410/` on [gpu-host]
Predecessor: `results-p0p1-u4-20261123/SUMMARY.md` (U4 four-key within-page unroll)

## Task

Reviewer's Phase 2 plan, two parts:

- **Phase A (evidence):** in U4, do the four K loads actually ISSUE before the first
  dependent wait? If yes → independent accumulators (A4) should compound the win;
  if LLVM serialised them back, U4's gain was loop/branch overhead and A4 is moot.
- **Phase B (experiment):** B1 = **A4** — independent four-accumulator far path
  (step-1 loop, four parallel online-softmax triples routed by j mod 4, pairwise
  merge at end), no unroll. B2 = **U4-A4** — the union of U4 and A4, built only
  after B1 is measured so each increment is attributable.

Hard rules (unchanged from P0/P1): never alter the split/combine interface, the
output layout (pm/pl/po), the sentinel behaviour, or the causal/rel-bias semantics.
A faster kernel that changes them is a failure, not a result.

## Phase A: the loads DO overlap — hypothesis confirmed

Disassembly of the far path, `g_ink_attn_split_span_l1` (evidence in
`evidence/disasm_far_L1.txt`, `evidence/disasm_far_U4.txt`):

**L1 (1 key / iteration).** Loop 0x16C8→0x18DC (back-edge 0x18D8→0x16CC).
Per iteration:

```
0x17B4  global_load_b32 v7, v[48:49]      # K (2 fp8 keys packed)
0x17CC  global_load_b32 v6, v[38:39]      # V
0x17D8  s_wait_loadcnt 0x1                # first wait: K done, V may be in flight
0x17DC  v_cvt_pk_f32_fp8_e32 ...          # first dependent VALU (K convert)
0x17F0  s_wait_loadcnt 0x0                # V done
```

Two loads outstanding; dependent compute starts after one load latency.

**U4 (4 keys / iteration).** Outer far-page loop head 0x1C00 (cmp 0x1C10, exit
0x1C18→0x1E1C, back-edge 0x1E18→0x1C0C); inner U loop (4 iters/page) head 0x16E0.
Per inner iteration:

```
0x17E4  global_load_b32 v7,  v[48:49]     # K0
0x17F0  global_load_b32 v29, v[38:39] +1024   # K1
0x17FC  global_load_b32 v38, v[40:41] +2048   # K2
0x1808  global_load_b32 v39, v[50:51] +3072   # K3
   ...  address arithmetic for V (s_wait_alu only — no load waits) ...
0x183C  global_load_b32 v6,  v[42:43]     # V0
0x1848  global_load_b32 v40, v[40:41] +1024   # V1
0x1854  global_load_b32 v41, v[44:45] +2048   # V2
0x1860  global_load_b32 v42, v[48:49] +3072   # V3
0x186C  s_wait_loadcnt 0x7                # FIRST wait: all 8 loads already issued
0x1870  v_cvt_pk_f32_fp8_e32 v[44:45], v7 # first dependent VALU
0x1878..0x18BC  s_wait_loadcnt 0x6 … 0x0  # staggered ladder, one per load
```

All 8 loads (4 K + 4 V) are issued back-to-back **before any load wait**; the
first dependent use waits for the oldest load only, and the waits are distributed
(7→0) so each use waits only for its own load. The compiler did NOT serialise
the loads back. Phase A verdict: **the overlap hypothesis holds**, so Phase B is
worth running — and it is, because the result turns out to matter.

## Phase B: what was built

Generators: `tools/c2/ablation/make_unroll.py` (modes `a4`, `u4a4`), bodies in
`tools/c2/ablation/bodies/` (L1 base `L1_specialized.loom` sha256
`85281f9b1e66…`; U4 body `11456243920d…`, unchanged from P0/P1).

- **A4** (`L1_A4.loom`, sha256 `1b946cd02ac5…`): the far path becomes a step-1
  loop over j carrying four online-softmax triples (m, l, a) as iter_args. Each
  iteration updates exactly the triple `T = j mod 4` (its K·q dot, rel-bias,
  online-softmax update, and a-accumulation) and passes the other three
  through; a pairwise merge (L1's `merge2` shape) combines the four triples at
  the end. Near path, far-page addressing, sentinel, output layout unchanged.
- **U4-A4** (`L1_U4A4.loom`, sha256 `c34aa9a75869…`): U4's unrolled full-page
  body, with each 4-key group updating ONE of the four independent triples
  (group g updates triple g) instead of the shared triple, plus the same
  end-merge. Partial pages keep the original scalar loop.

### Parser limitation hit (recorded for future kernel authors)

The natural A4 structure — one 12-result `scf.if` chain routing all 12 loop
results through the selected triple — does not parse under hrx-loom 0.3.0:

- 12-result `scf.if`, no nested producing if → compiles
- 12-iter-arg `scf.for`, trivial body → compiles
- 12-result `scf.if` **containing a nested producing `scf.if`** (depth 2 or 3)
  → `error [STRUCTURE/008]: yield has 0 operands, expected 12`

See `evidence/parser_limitation.txt` (test modules reproducible via
`tools/c2/ablation/phase2_parse_test.py`). A4 was therefore written as four
**sibling 3-result producing ifs** per iteration (update triple T iff is_T, else
passthrough) — the same pattern L1's near path already uses.

### Oracle gates

Full P3 @8192 fp8 matrix, per variant, before any timing:

| variant | real cells | swap negative control |
|---|---|---|
| A4 | 49/49 passed | failed as expected (correctness=None) |
| U4A4 | 49/49 passed | failed as expected (correctness=None) |

Numerics: the four-triple reassociation is exact (pairwise merge of
online-softmax states is the same operation L1's combine does); oracle
tolerance atol/rtol 0.005 has ample margin. All measurement cells below also
carried the per-replay correctness check (`correctness=passed`, 5/5 replays).

## Results

Device-side span-kernel time, IRPF profile, s4deepx fixture (4 pages, 1 row,
fp8), 5 replays/case, med = median of replay p50s. L1 measured three times to
bracket the variants (execution order: base A, A4, base B, U4A4, base C, then
U4 re-run for attribution). Full per-replay data: `evidence/phase2_timings.txt`.

| variant | VGPR (spill) | 184,000 med (µs) | 196,608 med (µs) |
|---|---|---|---|
| L1 (base A) | 64 (0) | 5,771.5 | 6,098.8 |
| L1 (base B) | 64 (0) | 5,662.2 | 6,056.1 |
| L1 (base C) | 64 (0) | 5,693.5 | 6,080.3 |
| **A4** | 72 (0) | 5,868.8 | 6,354.6 |
| **U4** (re-run) | 66 (0) | 4,106.5 | 4,411.9 |
| **U4A4** | 90 (0) | 4,523.2 | 4,945.8 |

Speedup vs same-session L1 (median of the three baselines; best-baseline in
parentheses):

| variant | 184,000 | 196,608 |
|---|---|---|
| A4 | **0.970x** (0.965x) — slower than L1 | **0.957x** (0.953x) — slower than L1 |
| U4 | **1.386x** (1.379x) | **1.378x** (1.373x) |
| U4A4 | **1.259x** (1.252x) | **1.230x** (1.224x) |

Replay spread is ≤2% everywhere (e.g. U4A4 @196,608: 4,884.9–4,998.0 µs), so
the gaps are real, not noise.

### Attribution (the point of the plan)

| increment | effect @196,608 |
|---|---|
| L1 → A4 (independent accumulators, no unroll) | −4.3% (slower) |
| L1 → U4 (four-key within-page unroll) | **+37.8%** |
| U4 → U4A4 (add independent accumulators to U4) | **−11.9% (4,411.9 → 4,945.8 µs)** |

**The independent softmax accumulators do nothing.** They cost ~5% of the far
path on their own, and on top of U4 they cost ~12%: U4A4 is clearly slower than
U4 (U4's max replay 4,529.6 µs is 355 µs below U4A4's min replay 4,884.9 µs —
the distributions do not touch).

## Mechanism

Why the accumulators don't help, even though Phase A says the loads overlap:

1. **The load batching is the whole win.** L1 keeps 2 loads in flight per
   iteration and starts dependent compute after one load latency; U4 issues 8
   back-to-back and staggers the waits (evidence above). That 4× deeper
   memory pipelining is what U4's +38% is.
2. **The "serial softmax state" was never the bottleneck.** In U4's disassembly
   the four per-iteration updates are already dual-issue
   (`v_dual_fmac_f32 … :: v_dual_max_num_f32`, 0x193C onward) and interleaved
   with the load-wait ladder; the compiler overlapped the dependency chain
   without help. Four independent triples buy no additional parallelism.
3. **They cost real instructions.** Static mix (evidence/compile_facts.json):
   A4 vs L1 — same 15 global loads, +58% VALU (185→293), +14 branches, +56
   register moves, +121 descriptor ops (the four sibling ifs each select all 12
   values). U4A4 vs U4 — +236 VALU, +24 branches, +104 register moves, +90 VGPR
   (66→90, still 0 spills, still 100% modelled occupancy / max_waves-limited,
   so this is instruction-throughput cost, not occupancy loss).
4. **The end-merge adds a serial tail** per far loop (two pairwise
   `merge2` operations on 128-wide states) that U4 doesn't pay.

## Conclusion and recommendation

- **Ship U4 as-is.** It remains the best far-path variant: 1.378–1.386x over
  same-session L1 at the two deep spans (and 1.336x in the P0/P1 session —
  consistent direction, session-to-session absolute levels drift ~10% with
  machine state, ratios are the stable quantity).
- **Drop A4 and U4A4** from the candidate set. The accumulator idea is
  disproven for this kernel shape at this occupancy; there is no evidence a
  different merge (e.g. 4-way at once) would recover 12%.
- **Next lever (not started, for a future phase):** the residual per-iteration
  cost in U4 is now ALU-side — fp8→f32 conversions (26 cvt in U4A4's static
  mix, 10 in L1) and the DPP subgroup reduce after each 4-key dot. If a further
  increment is wanted, that is where the evidence points, not at the softmax
  state. Deeper unroll (8 keys/page) would also deepen the load pipeline
  further but at ~24 more VGPR (66→~90+ as seen in U4A4); the register file is
  evidently the constraint to watch.

## Provenance

- Driver: `tools/c2/ablation/run_phase2.sh` (committed 5903b95); per-run
  driver logs in the raw dir on [gpu-host] (`evidence/driver.log` is the top-level
  one).
- Programs (sha256): L1 `36df971c…` (production prog_A body), A4 `fb226d09…`,
  U4A4 `34ced817…`, U4 `0822c935…` (all byte-verified on [gpu-host] before runs).
- Kernels (extracted, sha256 prefix): A4 l1 `1b946cd0…`, L1 l1 (P0) —
  unchanged from `results-p0p1-u4-20261123`.
- Session hygiene: before each run `held=0, in_flight=0`, resident tokens
  48–80; no cross-run interference.
- Service: Loom 0.3.0 (`[deploy-root]/venv03`), model inkling-fp8-4x192k @
  127.0.0.1:8402.
- Summarizer: `tools/c2/ablation/phase2_summary.py` (deterministic; re-run with
  the results dir as argument).
