# fulladv t=4 — per-family dispatch timing at the operating shape

Run 2026-11-27T17:32–17:44Z on [gpu-host] (192.168.4.15), R9700 (GPU-df296ae94fa9916a).
Ledger item #1 (30-REMAINING-LEDGER.md): per-family dispatch timing at the operating shape, t=4.

## What is measured

Each of the 40 distinct kernels of the deployed full-advance path
(`tmp/reproduce/live/llm.13762314.loom`, walk plan `tmp/adv_plan.json`, t=4) in its own
`check.case`, driven at the operating geometry (4 tokens, 4 spans, start=124,434, rows 0–3,
page maps + ring bases as in production). Device-side p50 per dispatch from profile replay
(`--measure=dispatch_complete --batch-size=1 --input-ring-count=1 --profile-final-batch=true`),
median of 3 replays, one `loom-benchmark` process per replay.

Clock provenance: peak sclk **3274 MHz** sampled during the 2-run warmup of the heaviest case
(18 samples; idle gfx12 reads 0–32 MHz even at power_dpm=high, so idle reads are not used —
2026-11-26 deep-sleep incident). Power level `high`. Floor gate 2095 MHz passed.

Service protocol: drain → stop `loom-serve-gfx12` → warmup + measure → restore with
completion probe (63 reasoning chars, http 200). See `run_fulladv.py`.

## Results (39/40 kernels)

See `results/table.txt` and `results/results.json`. Headline costs at t=4:

| kernel | p50 |
|---|---|
| g_head_mv_t4_q8 | 825,440 ns |
| g_ink_moe_gu_nvfp4_w1_k2304_r4 | 79,360 ns |
| g_moe_gu_q8_0_fused_q8_k2304_r4 | 51,400 ns |
| g_ink_moe_dn_nvfp4_w1_k1152_r4 | 41,440 ns |
| g_ink_attn_split_swa_span | 40,120 ns |
| g_moe_dn_q8_0_q8_k1152_r4 | 35,200 ns |
| g_mv_q8_0_k2304_t4_q8_r1 | 10,800 ns |
| (32 small kernels) | 3,280–8,480 ns |

`g_ink_attn_split_span_l1`: **FAILED** (GPU page fault; see below).

Caveats:
- Self-comparison oracles only (actual vs expected of the same buffer); the timing claim is
  independent of the oracle, but correctness of the kernels under zero fixtures is NOT
  established here (the c25 campaign carries the correctness evidence).
- Sub-10 µs kernels show large per-replay spread (first replay cold); medians of 3.
- Fixtures: weights/scratch zero-filled; metadata/origins (span records, ring bases, page maps)
  carry real operating values so the kernels walk the production data path.

## Module: lower-bound patches (4 kernels, 5 sites)

The standalone `loom-compile`/`loom-benchmark` pipeline (strict verification) rejects 4 of the
40 extracted kernels (SUBRANGE/009 / TARGET/005): `g_ink_rms_norm_plane`, `g_ink_concat_rms`,
`g_ink_sconv_stat_c2304`, `g_ink_sconv_commit_c2304`. Root cause: launch arguments with an
upper bound only (or none before an `index to offset` cast); the service's pipeline tolerates
this, the standalone pipeline does not. `build_fulladv.py` applies 5 pinned text-exact patches
adding lower bounds (a patcher that hits the wrong number of sites fails, not proceeds):

- `g_ink_rms_norm_plane`: `%pi = index.assume %idx_arg [range(%idx_arg, 0, 3), lt(%idx_arg, %pl)]`
- `g_ink_concat_rms`: same for `%ci` (0..3) and `%mi` (0..3)
- `g_ink_sconv_{stat,commit}_c2304`:
  `%chan_off_b = index.assume %chan_off_arg [range(%chan_off_arg, 0, 4294967295)]` before the cast

Safety proof (all call sites in the deployed program pass `index.constant` literals, grepped):
rms idx ∈ {0,1,2}; concat c_idx ∈ {0,1,2}, m_idx ∈ {0,1}; sconv chan_off ∈ {24576, 52224}.
The patches are strengthenings that hold at every call site. All 40 kernels then compile
clean (`loom-compile --root` per entry, `--target=amdgpu:gfx1201`).

## g_ink_attn_split_span_l1: GPU page fault (OPEN)

Reproducible on every run, both `dispatch_complete` and `case_end_to_end` modes:
`GCVM_L2_PROTECTION_FAULT` (client 10/TCP, PERMISSION_FAULTS 0x3) → `driver_failure
DATA_LOSS(15) gpu.event_wait` → "GPU queue is closed". Kernel page faults reading K/V from the
arena; the two faulting addresses are exactly one plane stride (64 MiB = pool 65536 × 1024 B)
apart — a K read and its V read at the same position.

Eliminated by bisection (variants, all with the same module, only fixtures changed):
- all-row-0 map (max arena offset ~186 MiB): faults
- uniform phys=100,000 (max offset 1.7 GB): faults
- uniform phys=500,000 (max offset 8.26 GB, near the 9.28 GiB arena end): HANGS (300 s timeout)
- start=0 (fresh path): HANGS
- every computed K/V offset is in-bounds for the declared 9,286,844,416 B arena under the
  case's own args (tokens=4 spans=4 blocks=12288 pool=65536 layer=0)
- the same arena's RING region (8.59–9.28 GB) is read successfully by the 12 GDN/SWA kernels
  in the same module — so the arena IS mapped at the tail
- record layout verified against both `g_gdn_slots` (fork = field 3) and `g_kv_offset8`
  (map_origin = field 4); fixture matches both
- origins buffer sized for the l1 case's blocks arg (12,288 entries/row; an earlier 8,192
  version OOB-read the map — that fault was fixed and is NOT this one)

Unresolved: the faulting offset is not explainable by any address computed from the case args
and fixture data; the access-sanitizer is unavailable on this device ("GPU feedback requires
control memory supporting 64-bit atomic addition"). Prime suspect: a codegen difference
between the service pipeline (libloomc, what loom-serve uses to compile the same kernel in
production without faulting) and loom-benchmark's default strict pipeline, or a
materializer placement issue specific to the 9.28 GiB buffer that the RING-tail reads happen
not to hit. Investigation filed on pi-dispatch.

**UPDATE (codeid, 2026-11-27):** resolved what the codegen difference is — see `CODEID.md`.
Same compiler/target/pipeline on both sides (two kernels byte-identical between bench and
live-service objects), but each process folds its own buffer-base addresses into immediates:
bench variant 746 insns (bases 0x04000xxx), service variant 812 insns (bases
0xE0000000_70000xxx). The instrument has never run the service's code; a bug unique to the
bench variant's schedule is now a candidate, as is one unique to the service variant.

## Contents

- `results/results.json` — full provenance + per-case p50/samples/spread/meta
- `results/table.txt` — human table
- `results/raw/<case>/r{1..3}.{jsonl,log}` — per-replay evidence (incl. the fault log)
- `fulladv.module.loom` — the 40-kernel module (sha256 in manifest below)
- `fixtures/fa_meta.npy` (40 i32), `fixtures/fa_orig.npy` (49,192 i32)
- `run_fulladv.py` / `build_fulladv.py` / `fix_fulladv.py` — the harness (failure-tolerant runner)
