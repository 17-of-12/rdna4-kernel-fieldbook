# norm/conv per-launch timing — attempted 2026-12-01, NOT MEASURABLE with this instrument

Status: **closed as not measurable**, with evidence. This is not a harness failure and not a
defect in the kernels; it is the profiler's capture window. Nothing here weakens the claim that the
family is unmeasured — it replaces "we have not measured it" with "we cannot measure it this way,
and here is what would change that."

## What was attempted

Per-launch device timing for the family with the largest dispatch count in the deployment —
`g_ink_mix2`, `g_ink_rms_norm_plane`, `g_ink_sconv_*`, `g_ink_add` (about 1,726 decode dispatch
sites; `lean-kernel/docs/30-REMAINING-LEDGER.md:97,163-166,190-194`) — at the t=4 operating shape,
using `loom-benchmark --measure=dispatch_complete --profile-final-batch=true` with three replays,
mirroring `tools/c2/run_fulladv.py`.

The harness is complete and dry-run green (20/20 offline, `--selftest` 9 gates). Six card runs were
spent getting the *gates* honest before the instrument's limit became visible:

| run | died at | why |
|---|---|---|
| 1 | warmup gate | expected module launch count (64), profiled final batch (16) |
| 2 | warmup gate | expected distribution count == sample count (64 vs 16) |
| 3 | warmup gate | expected `homogeneous_function` true; the distribution aggregates the whole case |
| 4 | per-case count gates | every case profiled **16** launches regardless of case size (64, 104, 140) |
| 5 | aggregation | `statistics.median([])` — a not-measurable case fell through to the results table |
| 6 | `CODEID_GAP` | completes the measurement loop, then cannot attribute code objects for the family |

Runs 1–3 were harness assumptions about warmup, and warmup is now **record-only** — it exists to
compile and pull the clock up and is used in no result. Runs 4–5 produced the classification below.
Run 6 is the terminal answer.

## The instrument limit, measured

Every profiled case comes back truncated, at a fixed capture size, with a heterogeneous
distribution:

```
g_token_info          : captured 32 of 129 rows (97 dropped)
g_ink_swa_fork_copy_all: captured 32 of 129 rows (97 dropped)
g_embed               : captured 32 of 129 rows (97 dropped)
g_ink_copy_buf        : captured 32 of 129 rows (97 dropped)
```

with the profiler's own warnings on the record: `dispatch_distribution_heterogeneous`,
`unstable_dispatch_p90_to_p50`.

Run 6's tally over the case set: **41 cases NOT-MEASURABLE**, 2 failed, then `CODEID_GAP` for
`['g_ink_mix2', 'g_ink_rms_norm_plane', 'g_ink_add', 'g_ink_sconv_commit_c2304',
'g_ink_sconv_commit_kv_c1024', 'g_ink_sconv_stat_c2304', …]`.

The two hard failures are informative rather than mysterious:

- `fulladv_step`: 15 command-operation rows, expected 1,731 — the chain case has the same truncation.
- `g_ink_add`: 0 dispatch_command_operation rows, expected 1 — a case small enough to be captured
  but with nothing attributable in the window.

## What this means for the ledger claim

The honest sentence is unchanged in direction and sharper in kind: **the norm/conv family still has
no per-launch device timing**, and now we know it cannot be obtained by profiling the deployment
shape — the capture window truncates at 32 rows per profile, so any case with more launches than
that yields a partial, heterogeneous window.

## The two paths that would measure it

1. **Single-launch module cases.** Build the module so each case is exactly one launch of one
   kernel (as `run_fulladv.py` did for 39 of 40 kernels), and take the p50 over replays rather than
   over launches inside one profile. This fits inside the capture window by construction and is the
   cheap route: the builder (`build_normconv.py`) already emits per-case modules; the change is to
   emit one launch per case and let `replays` supply the samples.
2. **Raise the profiler's capture window** (or add a per-launch sample-count flag) in
   `loom-benchmark`/`loom` — an upstream ask, the same shape as the fp8-KV geometry request: the
   tool caps what it records, and the cap is not configurable from our side.

Path 1 is ours and is one builder change; path 2 would need the SDK. Recorded in `TODO.md` so the
next session does not re-derive any of this.

## Harness changes that stay (all committed)

- **Warmup is record-only.** Three runs died on three different descriptions of a warmup profile,
  none of which the measurement depends on.
- **`NOT_MEASURABLE` is a first-class outcome**, classified from the profiler's own `summary`
  (`truncated_row_count`) and `dispatch_distribution.homogeneous_function`, recorded in its own
  table instead of the `FAILED` list. A red FAILED reads like a defect; a capture limit should read
  like one.
- **A not-measurable case never reaches the aggregation**, which is what crashed run 5.

## Card state

Every run drained, stopped, restored and verified the service; run 6's log ends
`[drain] admission=open (production accepting requests again)` /
`[restore] loom-serve-gfx12 http=200 completion_probe=ok (59 reasoning chars)`.
Independently re-verified after run 6: unit `active`, program `113c95b7…`, chat completion 200 with
reasoning content (drafting still live on the `draft2` deploy doc).

## Reproduce

```
scp tools/c2/normconv-timing-20261130/run_normconv.py [gpu-host]:[user-home]/nconv-t4/c2/normconv-timing-20261130/
ssh [gpu-host] 'cd [user-home]/nconv-t4/c2/normconv-timing-20261130 && \
  timeout 2700 python3 run_normconv.py module.loom plan.json <outdir> 3'
```
