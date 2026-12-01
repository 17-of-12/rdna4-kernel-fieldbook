# Prefill-capacity sweep (engine lane, pre-registered 2026-11-27)

Status: **not run**. The card was held by the kernel lane for the whole
availability window after probes 1–2 (the GPU lock refused every attempt), and
this sweep needs an exclusive window because each arm is a new registration
that restarts production. Everything below is prepared so one command per arm
can run in the next window.

## Question

`prefill_capacity` sets the packed epoch's token budget and is also the
compiled prefill shape. Probe 2 measured that at 4,096 a 124k prefill takes
48.25 s and each of three decoding streams advances only 34/33/34 tokens
(1.07–1.10 per 4,096-token epoch) — decode collapses to ~0.7 tok/s against
27.2 tok/s steady. At 2,048 there are twice as many epochs, each about half as
long, so each decoder should get about twice the tokens for roughly the same
wall time. At 1,024, about four times. The trade is prefill throughput and
first-token latency for everyone else.

## Rule (fixed before the first run; `analyze_sweep.py` computes it)

```
baseline = probe2-run2.json (capacity 4096): wall 48.253 s, T = 34/33/34
baseline_T = 33
per arm:  FAIRER      every stream's window tokens >= 2 * baseline_T  (>=66)
          PREFILL_OK  arm wall <= 1.20 * baseline wall  (<= 57.90 s)
recommendation: the smallest capacity that is FAIRER and PREFILL_OK
VOID if an arm failed, its program sha was not 472c4e01 before and after, or
the baseline is not the pre-registered one.
```

## Arms

| arm | `definition.prefill_capacity` | file |
|---|---:|---|
| baseline | 4096 | production (`[deploy-root]/deploy-fp8-4x192k-big.json`) |
| A | 2048 | `arm-2048.json` |
| B | 1024 | `arm-1024.json` |

Both arm documents reuse `[deploy-root]/Inkling-2-Mini-fp8kv/model.json` unchanged.
Only the registration definition differs, so the program stays the deployed
`472c4e01` and no kernel changes. Expect a fresh compile per arm (~6.5 min of
compile from `/v1/status`) because the prefill shape is compiled.

## Commands (on [gpu-host], once the GPU lock is free)

```
cd [user-home]/c2/engine-probes/sweep
cp [project-home]/projects/inkling/tools/c2/engine-probes/serve-variant.sh .   # from [ci-host]
./run_sweep.sh preflight         # live sha, service, lock, no existing backup
./run_sweep.sh 2048              # deploy -> probe -> verified restore
./run_sweep.sh 1024              # deploy -> probe -> verified restore
./run_sweep.sh analyze
```

`run_sweep.sh` refuses if the live program is not `472c4e01…`, if
`/var/lock/loom-bench.lock` is held, or if a backup already exists (a recorded
backup is provenance, never a scratch copy). Each arm ends with
`serve-variant.sh restore --from <backup>`, a program-sha check and a real
completion before the next arm starts.

## What it does not cover

- Quality: changing `prefill_capacity` changes the compiled prefill shape, so
  it is a program change in everything but hash. Any arm that wins needs the
  full `docs/23` ladder (L1/L2) and a KL arm against the deployed program
  before it is considered for production. This sweep only prices the latency
  trade.
- Context > 124k and more than four rows.
- Whether the same trade can be had without recompiling (an SDK-side cap when
  other rows are waiting), which is the vLLM mechanism and the better long-term
  answer.

## Friction

- The card is shared with the kernel lane and there is no reservation file
  beyond `/var/lock/loom-bench.lock`. The lock is respected, but it only tells
  a probe "not now"; it does not queue work or say how long the holder will
  run. A window request has to go through the owner.
