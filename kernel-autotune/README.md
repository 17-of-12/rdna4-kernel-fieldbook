# kernel-autotune — README

Target: **one** Radeon AI PRO R9700, gfx1201, PCI `64:00.0`, serving Inkling-2-Mini under Loom 0.3.0.
Primary KPI: aggregate decode tok/s with **two independent, genuinely populated long-context agents**.

This directory is the tuning project. The compatibility port that made gfx1201 work at all lives one
level up (`../work`, `../RESULTS.md`) and is **frozen**: nothing here edits it.

## Read in this order

1. `TOOLCHAIN.md` — what is actually installed on [gpu-host], and which parts of the external
   autotuning handoff are therefore not executable.
2. `PARAMETER-SPACE.md` — the real, legal knobs. Short version: the kernels expose **no** tiling or
   pipeline configuration, so the only legal search at the kernel level is hand-authored source
   variants; the deployment document exposes **13** scheduling fields, which is where the leverage is.
3. `BENCHMARK-METHOD.md` — how a candidate is measured and what counts as a win.
4. `CORRECTNESS-CONTRACT.md` — what must never change, including the relative-bias and `_pt` rules.
5. `BASELINE.md` — frozen hashes, environment, and the operator's measured numbers.
6. `RESULTS.md` — findings so far.

## Status

| phase | state |
|---|---|
| 0. toolchain inventory | **done** — see `TOOLCHAIN.md` |
| 0b. static compile-report audit of all 34 roots | **done** — see `PROFILE-STATIC.md` |
| 1. parameter-space audit | **done** — see `PARAMETER-SPACE.md` |
| 2. baseline freeze (hashes, environment) | **done** — `baselines/` |
| 3. prefix-cache and prefill behaviour probes | **done** — `RESULTS.md` §1 |
| 4. deployment-config sweep | **blocked** — needs an exclusive R9700 window |
| 5. kernel-variant search | **not started** — ranked targets exist (ts2 VGPR diet; 3 LDS-bound twins) |

## Hard rules (from the handoff, kept)

- Never touch `loom-serve.service` (gfx1151, :8400) or the gfx1151 package.
- Never restart, stop or reconfigure `loom-serve-gfx12.service` (:8402) without an approved window;
  a restart destroys the operator's live sessions.
- No clock, power, or machine-wide limit changes. No GPU resets.
- Never assume a device index: the R9700 is `amdgpu://GPU-df296ae94fa9916a` (`64:00.0`).
- Do not accept a throughput win that changes relative-bias, `_pt` tail, masking or session isolation.
- Every candidate is content-addressed and immutable; nothing is overwritten in place.
- The negative control must still fail: an unconverted base kernel must NOT compile for gfx1201.
