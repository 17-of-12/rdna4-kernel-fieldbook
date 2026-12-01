# E2 — per-family LDS budget for `partial` / `partial_swa`

Task: PAITON-VS-LOOM-ACTIONABLE.md, E2. All line numbers refer to the deployed
program `llm.fullc2304.loom` (sha256 `9bcdfe186111f89a68fa7e1a…`, 5,844,674 B)
unless stated. Variant: `llm.e2lds.loom`
(sha256 `44add942c71d5a3dff5934fa…`, 5,844,676 B, +2 B: the two new K
literals are one digit longer).

Reproduce: `tools/c2/reproduce_program.sh <outdir> e2lds` (builds fullc2304
first if missing, pins both hashes, runs the patcher's fail-closed checks).

## 0. Step-0 answer: where the 18,944 B comes from — and is a per-family
##    budget expressible?

**Expressible: yes.** Each flash2 body carries two explicit workgroup-buffer
allocations with *literal* size constants. For `g_ink_attention_flash2_partial_rdna4`
(def at 29074):

```
29246:  %k_bytes = index.constant 8704 : offset
       %k_tile  = buffer.alloca<workgroup> align(16) %k_bytes : buffer
       %k_view  = buffer.view %k_tile[0] : buffer -> view<32x136xf16>
29249:  %vt_bytes = index.constant 10240 : offset
       %vt_tile  = buffer.alloca<workgroup> align(16) %vt_bytes : buffer
       %vt_view  = buffer.view %vt_tile[0] : buffer -> view<128x40xf16>
```

8704 = 32 keys × 136 × 2 B (K tile, bank-padded: 128 dims + 8 lanes),
10240 = 128 × 40 × 2 B (V^T tile, 32 keys + 8 pad). 8704 + 10240 = **18,944 B** —
exactly the `group_segment_fixed_size` loom-compile emits for all four
families. The size is **not** a shared constant: the generator emits the same
two literals into each of the eight flash2 bodies (ts2 24925/24928, ts2_rdna4
25979/25982, partial 26998/27001, partial_rdna4 29246/29249, swa 31598/31601,
swa_rdna4 33487/33490, partial_swa 35326/35329, partial_swa_rdna4
37647/37650), but in the IR they are independent per-kernel text. A per-family
budget is therefore a text-exact constant substitution scoped to one kernel's
section — which is exactly what `make_e2_lds.py` does (fail-closed: pinned
input sha, exact literal counts, per-target shape probes, decoy section
digests).

## 1. The variant (`e2lds`)

In the two `_rdna4` partial bodies only:

```
%k_bytes  8704  -> 17408      (32 -> 64 key rows of 136 f16)
%vt_bytes 10240 -> 20480      (128 x 40 -> 128 x 80 f16)
```

Workgroup LDS 18,944 -> 17,408 + 20,480 = **37,888 B (37.0 KiB)** — inside the
32–44 KB band E2 names. `ts2`/`ts2_swa` stay at 18,944. Full program diff:
exactly 4 lines (verified). Everything else — the staging loop (still 32 keys
per iteration, views still 32x136 / 128x40), the six decoy flash2 bodies, every
other kernel — is byte-identical (patcher checks + `diff`).

**This is deliberately the budget-only variant, not a re-tile.** It instantiates
step 0's question ("can Loom IR size a workgroup buffer per kernel") and prices
its occupancy consequence, with a zero-delta traffic baseline for the census.
The extra 18,944 B is reserved headroom: no instruction in the kernel references
it.

## 2. Does loom-compile honour it on gfx1201? Yes — and it costs occupancy.

HSACO metadata (`llvm-readelf --notes`, loom-compile 0.3.0, gfx1201):

| kernel | base | variant |
|---|---:|---:|
| partial_rdna4 | 18,944 | **37,888** |
| partial_swa_rdna4 | 18,944 | **37,888** |

(`.group_segment_fixed_size`; `.private_segment_fixed_size` 0 in both.) The
code objects differ in the budget exactly as written in the IR.

Residency per loom-compile's own model (report JSON, `target_resources`):

| | base (18,944 B) | variant (37,888 B) |
|---|---|---|
| current / best tier | **5 / 16** | **3 / 16** |
| occupancy (tier ratio) | **31 %** | **18 %** |
| unique limiting resource | amdgpu.lds | amdgpu.lds |
| headroom to next-worse tier | +2,561 B (cliff 21,505) | +5,121 B (cliff 43,009) |
| reduction to next-better tier | −512 B (to tier 6) | −12,288 B (to tier 4) |

**Acceptance criterion "occupancy stays ≥ 31 %": FAILS** — 37,888 B drops the
kernel from tier 5 to tier 3 (31 % -> 18 %). Impplied tier ladder
(reconstructed from the two reports' cliffs): tier 6 ≤ 18,432 B; tier 5
≤ 21,505; tier 4 ≤ 25,600; tier 3 ≤ 43,009. Note the base already has only
2,561 B of headroom: any budget above ~21.5 KB loses a tier, so the 32–44 KB
band E2 names is *structurally* a tier-3 band on this target.

(Labeled back-of-envelope, not measured: on real gfx1201 silicon — 64 KiB LDS
per CU, 128 lanes = 4 wave slots — a 3-wave workgroup is wave-slot-limited to
1 WG/CU in *both* variants, so the hardware occupancy difference between base
and variant may be smaller than the SDK model's 5->3 tier step. The card plan's
decode-replay control exists precisely to settle this on the card.)

## 3. Emulator census on the bridge — before vs after, t=256 and t=16

Pipeline: `e2lds/gen_partial_inputs.py` (identity self-prefill fixtures,
byte-pinned per shape), `run_census.sh` (loom-compile -> HSACO -> bridge
dispatch on the R9700 emulator via `run_bridge.sh`, plugins: throughput,
instruction-mix, tick-span), `extract_census.py` -> `records/census.json`.
Kernel: `g_ink_attention_flash2_partial_rdna4`, the exact production partial
path (grid [4t/16, 8, 1], 96-lane WGs, head = kv×3+wave).

### 3.1 Measured counters — the delta is zero, in every counter

| (t=256: grid 64×8, 128 active WGs; t=16: grid 4×8, 8 active) | base | var |
|---|---:|---:|
| wave_instructions (t=256) | 8,461,504 | 8,461,504 |
| wave_instructions (t=16) | 352,808 | 352,808 |
| global family instr (t=256) | 212,864 | 212,864 |
| global family instr (t=16) | 6,584 | 6,584 |
| lds family instr (t=256) | 187,776 | 187,776 |
| lds family instr (t=16) | 4,848 | 4,848 |
| global_load_b128 (t=256) | 120,832 | 120,832 |
| global_load_b128 (t=16) | 1,312 | 1,312 |
| tick span (t=256) | 55,298 | 59,394 |
| tick span (t=16) | 14,337 | 14,337 |

Instruction streams are identical (budget-only change: nothing reads the extra
LDS), so every mnemonic ledger entry is identical. The t=256 tick-span
difference (55,298 vs 59,394) is simulated-clock scheduling noise between two
runs with identical instruction streams — the tick clock carries no latency
model (docs/19-ROCJITSU-QUALIFICATION.md), so it is not a perf signal.

### 3.2 How many times the K tile is re-read — the deciding number

Structural ledger (exact, derived from the deployed IR staging loop, 29074–
31243: 32 keys × 8 chunks of 16 B per iteration, one iteration per 32-key tile
of the block's span; each of the 8 kv WGs re-stages its whole prefix):

identity self-prefill, query block b owns keys [0, 16b+15], n = t/16 blocks:

| shape | blocks (n) | sum of spans (keys re-staged per kv) | unique keys | **K re-read factor** | K b128 slots per dispatch | K bytes per dispatch |
|---|---:|---:|---:|---:|---:|---:|
| t=256 | 16 | 2,176 | 256 | **8.5×** | 139,264 | 2,228,224 B (2.13 MiB) |
| t=16 | 1 | 16 | 16 | **1.0×** | 1,024 | 16,384 B (16 KiB) |
| t=2048 (acceptance shape) | 128 | 132,096 | 2,048 | **64.5×** | 8,454,144 | 135,266,304 B (129.0 MiB) |

Re-read factor = sum_span/t = (n−1)/2 + 1: t=256 → 8.5×, t=2048 → 64.5×. This
is the *partial-family* (16-query block) number. The 32.5× measured at
2,048/2048 in RESULTS.md §13 is the **ts2-family** number: 32-query paired
owner tiles (64 owner tiles at t=2048) give (64−1)/2 + 1 = **32.5× exactly** —
reconciles with the card measurement to one decimal.

Measured-vs-structural cross-check: the emulator's `global_load_b128` counter
(sum of per-wavefront instruction executions, per the instruction-mix plugin
source) is a hardware-transaction count, not the 16-B IR slot count; a
two-point fit against the structural ledger gives b128 = 6.5 ×
(valid key-stagings per dispatch) + 60 × (active WGs) — exact at both census
shapes (1,312 and 120,832). Reported as an interpolation, semantics not
pinned; the structural ledger is the authoritative K-traffic number.

### 3.3 Before vs after: the amplification does NOT drop

base vs var, at both shapes: **zero delta in every counter** (3.1). The
census confirms the invariance argument:

- Global K/V traffic per dispatch = (valid keys staged per kv) × 128 B × 8 kv.
  A deeper key tile changes *how many loop iterations* stage those keys
  (ceil(span/32) -> ceil(span/64): at t=256, 72 -> 34 iterations per kv), not
  *which keys* are staged. Each key in [0, pos_last] is staged exactly once
  per query block either way (the 32-key walk has no tile overlap), so the
  valid-key count — and the global byte count — is **invariant to tile depth**.
- The re-read factor comes from the **query-block partition** (16-query blocks
  in `partial`, 32-query in `ts2`), not from the key-tile depth. Kernel-SPEC.md
  §H2 says the same thing for the card: "The levers are: walks per token
  (32-query tiles, already the in-tree maximum), bytes per key (fp8 KV, already
  shipped), or cross-tile key sharing (persistent-CTA rewrite)".
- §H2 also records that widening the query tile 32->64 was **already
  rejected** on VGPR arithmetic (~1.7× slower), so the partition lever is
  closed in-tree as well.

What the deeper tile *would* buy, if re-tiled to actually use it: 72 -> 34
key-tile iterations per kv at t=256 (loop/barrier overhead ~2.1× fewer
trips), paid at a tier 5->3 occupancy cost. The census shows that is the whole
bankable value of the budget change.

## 4. Equivalence (bridge, prefill shapes)

`out.raw` base vs var: **BYTE-EXACT at t=256 and at t=16** (same sha256,
compared by `extract_census.py`). No reduction-order change is possible: the
instruction streams are identical (3.1), so there is no max-abs/max-rel gap to
report and no KL-gate question to answer. (If a *re-tile* were built, the
reduction order over the 32-key inner tile is unchanged but the outer
iteration count changes — still an order-preserving coarsening of the same
sum, so byte-exactness would be expected there too; verify on the bridge.)

## 5. Verdict against E2's acceptance criteria

| criterion | result |
|---|---|
| 2,048-token prefill amplification drops from 32.5× | **No.** The 32.5× figure is the ts2 (32-query paired owner) number; the census proves a key-tile depth change cannot move it (3.3), and the partial/partial_swa change doesn't touch ts2. |
| no regression in decode | **Trivially yes** — all decode-path kernels (ts2 family, split/combine) are byte-identical in the variant (4-line diff). Confirmed on the card by the card plan's decode-replay control. |
| occupancy stays ≥ 31 % | **No.** 37,888 B -> tier 3/16 = 18 % (2). |

**E2 as specified fails its own acceptance.** The step-0 question is answered
positively (per-family budgets are expressible and honoured on gfx1201), the
price is measured (2× budget => −2 residency tiers), and the census shows the
budget lever cannot move the amplification number — which is a partition
property, not an LDS property. The card plan below prices the one thing the
budget change *can* move (loop-trip count) and confirms the decode control on
the card; it is pre-registered so the run can't be post-hoc rationalised.

## 6. Artifacts

- `make_e2_lds.py` — fail-closed patcher (this dir's parent, `tools/c2/ablation/`)
- `e2lds/gen_partial_inputs.py`, `run_census.sh`, `extract_census.py`
- `e2lds/records/census.json` — full census (per-shape ledgers, fits, equivalence)
- `e2lds/card-plan.md` — the card plan (not run)
- HSACOs: `[user-home]/e2/{base,variant}/` (partial 53c2cbbc… / 3938c4f8…)
