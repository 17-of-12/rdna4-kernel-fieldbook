# L1 span timing run — 2026-11-23 ([gpu-host] R9700, gfx1201)

Deliverable run for `g_ink_attn_split_span` per-dispatch DEVICE timings at
184,000 context depth, span lengths 1/2/4/8/16 (production decode with
draft_depth=0 verifies ~1 token per span, so length=1 is the shape that matters).

[gpu-host] run dir: `[user-home]/c2/results/l1final-20261123-084547`
Fixtures: `[user-home]/c2/scratch/fixtures-l2` (2.09 GB, C25_DEPTHS=8192,184000)
Driver: `../run_l1_final.sh` (this run's output: `driver.out`)

## Result — device p50 (quoted) and host p50 at ctx=184,000

| span length | check | host p50 (ns) | device p50 (ns) | device (ms) |
|---|---|---:|---:|---:|
| 1  | pass | 3,143,263  | 2,571,080  | 2.5711 |
| 2  | pass | 3,566,707  | 2,992,840  | 2.9928 |
| 4  | pass | 4,878,055  | 4,339,640  | 4.3396 |
| 8  | pass | 9,047,171  | 8,565,440  | 8.5654 |
| 16 | pass | 17,656,039 | 16,415,720 | 16.4157 |

- **device p50** = `profile_replay.dispatch_timing.dispatch_distribution.duration_ns.p50`
  (GPU dispatch duration, what is quoted in the report).
- **host p50** = `benchmark_result.measurement.operation_timing_ns.p50`
  (host-side wall of the same dispatch_complete measurement; includes ~0.5 ms
  launch/queue overhead at length 1).
- Measurement: quiet card, `loom-serve-gfx12` drained + stopped for the run and
  restarted afterwards (health 200 + completion probe 200 verified).
- Flags: `--measure=dispatch_complete --batch-size=1 --input-ring-count=1
  --profile-final-batch=true --output-format=jsonl` on
  `amdgpu://GPU-df296ae94fa9916a` (AMD Radeon AI Pro R9700).

## Correctness (all 12 pass, 3/3 expectations each: pm/pl/po)

loom-test on the self-contained module: `c25_span8192`, `c25_span184000`
(previously passing l16 cases — regression-checked), `c25_swa8192`,
`c25_swa184000` (SWA regression), and `c25_span{8192,184000}_l{1,2,4,8}`.

## What was broken and the fix

1. **Arena padding broke the V plane (the l16 regression).** `g_kv_offset`
   computes the byte offset as `(plane*pool + slot) * 2048` with `pool=ctx`, so
   the V plane sits at arena row `ctx`. Padding the arena to `ctx+16` while
   keeping `pool=ctx` shifted every V read: keys 0..15 read K-padding garbage,
   keys >=16 read V row `p-16`. Fix: arena is exactly `(2, ctx, 1024)` and the
   check declares `tensor<2x{ctx}x1024xf16>`.
2. **The reference, not the kernel, poked past the arena.** For length<4 the
   kernel duplicates slot 0 `(tok_0, pos_0)` for the missing group slots (has_i
   guards), counts them into `pos_last`, and never stores them — so for length=1
   `pos_last = start` and the kernel reads keys `[0, ctx-1]` only. The old
   `span_ref` used `pos_last = pos0+3` unconditionally and IndexErrored on a
   size-ctx arena. Fix: `span_ref` models the 4-slot group; missing slots are
   never stored (output keeps its 0 fill). `span_ref` validated bit-exact
   against an independent brute-force model of the kernel (scratch
   `tmp/test_spanref.py`).
3. **l1 check cases read nonexistent `sspan_*_l1_q/r.npy`.** q/r are shared with
   the base span; `gen_checks25.span_case` now reads them from the base tag.

## Reproduce (on [gpu-host])

```bash
cd [user-home]/c2/scratch
C25_DEPTHS=8192,184000 python3 -u fixtures25.py [user-home]/c2/scratch/fixtures-l2
./run_l1_final.sh   # correctness (12 cases) -> drain/stop service -> 5 benchmarks @184000 -> restore
```
