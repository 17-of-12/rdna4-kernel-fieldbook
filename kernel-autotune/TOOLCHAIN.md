# TOOLCHAIN.md — what is actually on [gpu-host] (inventory, 2026-11-21)

Everything below was executed on the host, not assumed. Raw dumps: `baselines/<stamp>/`.

## Loom

`[deploy-root]/venv03` (the R9700 deployment) and `[deploy-root]/venv` (the gfx1151 deployment) both:

```
loom-serve 0.3.0 (commit e2c41a720363911c04606ce0f4417e2d55630352)
```

`pip index versions hrx-loom` -> `Available versions: 0.3.0, 0.2.0, 0.1.0`, installed 0.3.0 = **latest
published**. There is no version lever: a fix upstream has to be waited for, not installed.

CLIs present in `venv03/bin`:

| tool | useful here? |
|---|---|
| `loom-compile` | yes — exact-target compile, `--config=k=v`, `--compile-report=details`, IR dumps |
| `loom-compile-report` | yes — `show` / `diff` / `suggest` over compile reports |
| `loom-link` | yes — required before compile for this package (fragments are not standalone roots) |
| `loom-test` | **unusable as shipped** — needs `check.case`/`check.scenario` records; the program declares **0** |
| `loom-benchmark` | **unusable as shipped** — needs `check.benchmark` records; the program declares **0** |
| `loom-check`, `loom-lint`, `loom-format`, `loom-opt`, `loom-run`, `loom-export-cxx`, `loom-import-cxx`, `loom-fetch`, `loom-serve-sandbox` | present |

`--version` on `loom-compile`, `loom-test`, `loom-benchmark` and `loom-link` prints
`FLAGS ERROR: (╯°□°)╯︵👻` — they parse flags strictly and reject unknown ones. Use `--help`.

## Profiling

```
command -v rocprofv3  -> nothing
command -v rocprof    -> nothing
ls /opt/rocm*/bin/rocprofv3 -> nothing
cat /opt/rocm/.info/version -> nothing (no ROCm userland installed)
```

**Consequence: the handoff's §6.2 profiling plan cannot run.** There are no PMC counters, no kernel
traces, and no way to attribute per-kernel GPU time without installing ROCprofiler-SDK and a ROCm
userland that Loom does not require. Loom ships its own AMD runtime (`amdf-*`), which is why the
stack works without ROCm.

What that leaves, in decreasing order of trustworthiness:

1. **Client-side wall time and TTFT** with the server's own `/metrics`, `/v1/requests`,
   `/v1/sessions` accounting (tokens, batches, phases, per-session positions). This is honest and
   directly relevant, and it is what §1 of `RESULTS.md` uses.
2. **Static compiler evidence** — `loom-compile --compile-report=details` plus
   `loom-compile-report show/suggest`: registers, LDS, spills, occupancy, instruction mix, no GPU
   contention. This can reject a bad kernel without ever running it.
3. **Authored `check.case`/`check.benchmark` records** — the only way to get per-kernel timings.
   Requires writing oracles and benchmark declarations for fragments that cannot compile standalone.
   Real work, days not hours; see `PARAMETER-SPACE.md` §3.
4. GPU busy/clock/VRAM/GTT via sysfs, which says nothing about which kernel is hot.

## Hardware

```
64:00.0  Navi 48 [Radeon AI PRO R9700] 1002:7551 (rev c0)
link: 32.0 GT/s (PCIe 5.0) x16   <- no link-width degradation, so eGPU is not the constraint here
```

R9700 usable VRAM 31.86 GiB. iGPU: gfx1151, 119.39 GiB system RAM shared via GTT.

## Services (do not disturb)

| unit | device | bind | state |
|---|---|---|---|
| `loom-serve.service` | iGPU gfx1151, original package | `0.0.0.0:8400` | enabled, active |
| `loom-serve-gfx12.service` | R9700 `amdgpu://GPU-df296ae94fa9916a` | `0.0.0.0:8402` | enabled, active |
| `radiance-test` container | R9700 | stopped | preserved |
| vLLM `vllm-qwen35` | R9700 `05:00.0` | `:8081` | production, untouched |

The observer endpoints (`/metrics`, `/v1/status`, `/v1/requests`, `/v1/sessions`, `/logz`,
`/dashboard/`) run no inference and are safe to poll at any time.

## Profiling — UPDATED 2026-11-23: we do have a profiler

Earlier entries in this file, and RESULTS.md sections 4 and 8, say "no profiler, no PMC counters,
per-kernel time is unmeasurable". **That is superseded.** Loom's own tooling writes IREE HAL **IRPF**
profile bundles and decodes per-dispatch **device** timestamps.

Working recipe (quiet card; stop production first, restore after):

```
loom-benchmark module.loom --benchmark=@case --device=amdgpu://GPU-df296ae94fa9916a \
  --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
  --profile-final-batch=true --profile-artifacts-dir=<dir> \
  --output-format=jsonl --output=<file>.jsonl
```

- `profile_replay.dispatch_timing.dispatch_distribution.duration_ns` is **device** time (p50/p90/max).
- `operation_timing_ns` is host wall clock; the two agreed within 3-5% on our kernels
  (split_span @184K: 17.61 ms host vs 17.08 ms device).
- Bundles land in `--profile-artifacts-dir` as `*.irpf`.
- **Counters do not work on this card**: `--profile-data=counter-ranges --profile-counter=SQ_WAVES`
  returns `profile.c:633 UNIMPLEMENTED; unsupported GPU profiling data families 0x400`. Occupancy
  must therefore come from the compile report's `residency_constraints`, not from PMCs.
- Do not install ROCm userland hoping for rocprofv3: Loom dispatches on its own KFD user queues and is
  invisible to it.

### Optional reader

`ROCprofGUI` (github.com/pwilkin/ROCprofGUI) imports the same IRPF containers and adds a GUI,
per-wave/ISA views and 31 MCP tools on `127.0.0.1:8765` (bearer token). It has a gfx1201 validation
report. It is **not installed here** - building it needs Rust + Tauri, and the CLI already returns the
dispatch timing we need. Install it if per-wave or ISA views become necessary.

### Known gfx1201 issues worth checking, not yet reproduced here

- ROCm/TheRock #8634: certain one-wave grid sizes (2048/4096/6144 workgroups) cost ~8 us extra on the
  R9700. Millisecond-scale irrelevant to the attention work, but relevant when tuning prefill grids.
- ROCm/hrx-system #1452: register spills in Loom's gfx1201 Q4 GEMM with a fused RMSNorm prologue
  (closed, but the reproducer is a useful template for spotting compiler-generated regressions).

## Agent tooling

- `loom-skills` (github.com/loom-fun/loom-skills): nine Loom skills installed to `~/.agents/skills`
  (`loom`, `loom-setup`, `loom-port-llm`, `loom-roofline`, `loom-optimize`, `loom-benchmark`,
  `loom-fleet`, `loom-migrate`, `loom-kb`, `loom-demo-ui`). Pi picks them up as `/skill:loom` on a
  fresh session. `loom-roofline` and `loom-optimize` are the methodology this project has been
  reconstructing by hand.
- `loom-compile-report show|suggest|diff` is the static half of the loop and is already wired into
  `bin/audit-static.py` and the C2 harness.
