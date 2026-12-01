# RDNA4 Kernel Fieldbook

Measured, pre-registered kernel engineering for AMD RDNA4 (`gfx1201`), written up while the work was
happening. A fieldbook rather than a library: what was tried, what was registered in advance as the
decision rule, what the card actually did, and what turned out to be wrong.

This repository is the **execution layer's** public surface. The proofs live in
[`wavetheorem`](https://github.com/17-of-12/wavetheorem): certificate packages, contracts, challenges,
and the pinned verifier. This repository holds the harnesses, the window records and the measured
results that those proofs talk about — and, where the two do not meet, it says so.

## What is here

| path | what it is |
|---|---|
| `METHODOLOGY.md` | how a card window is run: pre-registration, paired sampling, minimum detectable effect, sabotage controls, what voids a window |
| `kernel-autotune/RESULTS.md` | the measured record — dispatch-chain waste figures, the SWA conv fusion saving, capture-window limits, per-shape throughput |
| `kernel-autotune/BENCHMARK-METHOD.md` | the measurement protocol those numbers obey |
| `tools/c2/**/README.md` | dated, pre-registered experiment briefs, each with its gates written before the card was touched |
| `tools/` | the harnesses: the timing ladder, the soak round driver, the variance and gate tooling |
| `CERTIFICATION.md` | which deployed kernels are covered by a proof, and which are not |

## What is deliberately not here

- **The deployed program bytes.** They live in the serving tree with the model. Artifacts here are
  identified by sha256 and reproduced from that tree, not copied into this one.
- **Raw captures and built packages**: `.jsonl` per-dispatch streams, `.stdout`, `.npy` arenas, `dist/`
  packages. They are inputs and outputs of the harnesses above, reproducible from them.
- **Host detail.** Absolute paths and machine names are replaced with placeholders at export time.

## The rule this repository tries to obey

A result is published only with what makes it checkable: the shape, the program hash, the gate that was
registered before the run, and the raw measurement it was computed from. Negative results are published
the same way. Where a claim could not be established, the record says *not established* rather than
leaving a number to imply more than it measured.

Two examples, because they are the kind of thing this repository exists to stop:

- A window that reported "4x184k deterministically fails registration on a memory ceiling" was, on
  re-reading its own artifacts, a request-time disconnect after which the service did need a restart —
  and the arms involved were labelled with depths they did not run. The correction is in
  `kernel-autotune`'s parent window record, next to the original claim.
- The deployed attention split kernel at 96 threads x 8,192 workgroups with page-mapped fp8 KV and a
  z-grid is **not certified**, and cannot be until the verification machine gains a z axis and a load
  index. `CERTIFICATION.md` states that as a count: 0 of 164 deployed kernels have a certificate known
  to apply to the deployed text.

## Reading order

`METHODOLOGY.md` → `kernel-autotune/BENCHMARK-METHOD.md` → `kernel-autotune/RESULTS.md` → the dated
briefs under `tools/c2/`. The briefs are the interesting part: they show the decision rules before the
measurements, which is the only way a number in `RESULTS.md` means anything.
