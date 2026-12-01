# RDNA4 Kernel Fieldbook

Experimental GPU kernel engineering for AMD RDNA4.

This repository documents the development, optimisation and validation of GPU kernels for local large
language model inference, with an initial focus on the AMD Radeon AI PRO R9700 (`gfx1201`), Loom, and
Inkling 2 Mini. It records the experiments behind the engineering: what was attempted, how success was
defined in advance, what the hardware measured, what shipped, and what failed.

A fieldbook rather than an inference engine or a kernel library. Performance is never assumed from a
successful compile or a theoretical estimate: each experiment carries predefined decision criteria, a
correctness check, a controlled measurement on the card, and an explicit statement of what it did not
establish. Negative results are published the same way as positive ones.

Formal verification is developed separately in [WaveTheorem](https://github.com/17-of-12/wavetheorem).
The Fieldbook documents empirical behaviour; WaveTheorem establishes mathematical properties. Neither
substitutes for the other, and the gap between them is measured rather than glossed — see
[Formal verification](#formal-verification) below.

## Tested hardware and software

| | |
|---|---|
| GPU | AMD Radeon AI PRO R9700, 32 GiB, `gfx1201` (RDNA4), wave32 |
| Runtime | Loom serve/build, fp8-e4m3 KV storage |
| Model | Inkling 2 Mini (weights not distributed here) |
| Measurement | Rocjitsu dispatch timings, per-shape throughput ladders, soak rounds |

## Selected findings

Each figure is followed by the qualifier that makes it meaningful, and links to the record.

| Finding | Result | Qualifier |
|---|---|---|
| [Long-context concurrency](kernel-autotune/FP8-RESULTS.md) | **4 sessions at 193,140 resident tokens each** on one 32 GiB card | fp8 KV, 28 GiB pool, admitted at `prefix_cache_capacity=2` |
| [KV footprint](kernel-autotune/FP8-RESULTS.md) | **16 KiB per token** in fp8 | measured four-session charge 4,096 B/token incremental; the widely quoted 16,384 B/token is 4x that |
| [Attention throughput](kernel-autotune/RESULTS.md) | **90.67 → 121.12** aggregate tok/s | historical four-session greedy-decoding experiment; not the current deployment |
| [SWA convolution fusion](kernel-autotune/RESULTS.md) | **10,200 → 4,120 ns** per chain, **6,080 ns saved (59.6 %)** | isolated dispatch chain at `t=16`; scaled to ~0.24 ms/step at 120 dispatches/step |
| [KL against FP16](kernel-autotune/KL-CAPTURE-NOTES.md) | **0.00304 mean KL**, 99.72 % top-1 | 184K-token corpus, sampled positions; not a full-distribution guarantee |
| [Software prefetch](kernel-autotune/FP8-EXTERNAL-NOTES.md) | **rejected: 5.9 % regression** | measured, then abandoned rather than tuned around |
| [Dispatch waste](kernel-autotune/RESULTS.md) | 8 chains ranked by payoff | per-dispatch cost 0.67 us; upper bound ~4.4 % of a decode step |

## What is here

| | |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | how a card window is run: pre-registration, paired sampling, minimum detectable effect, sabotage controls, what voids a window |
| [kernel-autotune/BENCHMARK-METHOD.md](kernel-autotune/BENCHMARK-METHOD.md) | the measurement protocol those numbers obey, including sampling profiles |
| [kernel-autotune/RESULTS.md](kernel-autotune/RESULTS.md) | the engineering ledger: every window, its gates and its outcome |
| [kernel-autotune/FP8-RESULTS.md](kernel-autotune/FP8-RESULTS.md) | the fp8 KV package: capacity, throughput, lessons |
| [CERTIFICATION.md](CERTIFICATION.md) | which deployed kernels have a proof, and which do not |
| `tools/c2/*/README.md` | dated experiment briefs, gates written before the card was touched |
| `tools/` | harnesses: timing ladder, soak driver, variance and gate tooling |

`STATUS.md` and `REPRODUCE.md` are **historical records** of earlier deployments and are kept intact.
The current deployment manifest is `CERTIFICATION.md`, which pins the deployed program hashes.

## Evidence model: what is published, what is retained

A result is published with the shape, the program hash, the gate registered before the run, and the
summary the gate decided on. Raw per-dispatch streams, `.stdout` captures, arena fixtures and built
packages are **retained, not published**: they are large, and they are inputs and outputs of the
harnesses here rather than evidence a reader can interpret alone. That is a deliberate split, not a
contradiction:

| a reader can | how |
|---|---|
| read the method and the decision rules | in-tree, per window |
| inspect every reported result and its qualifier | in-tree, `kernel-autotune/` |
| inspect the harness that produced it | in-tree, `tools/` |
| recompute a reported statistic from its summary | in-tree summaries carry the per-round samples |
| recompute from the original raw capture | **not from this repository** — request via an issue |
| re-run on hardware | requires the model, the SDK version and a gfx1201 card |

Artifact identity is by sha256 in [CERTIFICATION.md](CERTIFICATION.md). A hash establishes identity;
it does not substitute for the artifact, and this repository does not pretend otherwise.

## Formal verification

Counted from the certificate manifests in WaveTheorem, not from prose:

| package | proved claims | of which | status |
|---|---:|---|---|
| `g_dsp_zero_state` | 5 | concrete | machine trace and value semantics |
| `kvstore-paged-f16`, `-f16-live` | 4 + 4 | symbolic | address scheme, unique writers, coverage; one `unsupported` each |
| `kvstore-paged-indirect` | 3 | symbolic | page-table injectivity and exactly-once coverage |
| `slot-copy-reduced` | 3 | concrete | reduced geometry only |
| `q3-flash2-ts2-rdna4`, `strata-r9700` | 0 | — | source intake, `not_attempted` |
| **total** | **19** | 8 concrete, 11 symbolic | 2 unsupported, 15 not attempted |

**Against the deployed text: 0 of 164 deployed kernels.** A certificate proves the listing it was
given. No gate yet compares a certificate's listing with the copy inside the deployed program, so the
correspondence is *not established* rather than assumed. That is the honest number, and it is the
number this repository exists to keep visible.

Text identity has since been measured (`tools/check_kernel_identity.py`): **1 of 164** deployed
kernels is byte-identical to a certificate listing — `g_dsp_zero_state`, 778 B, sha256
`6e9f2f3c26f5d561`. Two more share a *name* with a certificate but not its text
(`g_dsp_kv_store_paged`, `g_ink_attention_flash2_ts2_rdna4`), which is the shape most easily mistaken
for coverage, and the other 161 have no listing at all.

Identity is not certification. The five `g_dsp_zero_state` claims are scoped to `demo shape (task.json)`
— grid 1, block 256 — while the deployed listing is parametric in `%blocks` over `[1, 1024]`, so the
certificate covers the deployed invocation only once the proof is lifted over that range or the
deployed call is shown to use grid 1. The attention split family at 96 threads x 8,192 workgroups with
page-mapped fp8 KV and a z-grid needs two additions to the verification machine first — a z axis and a
load index — which is CPU and Lean work, not card work.

## Negative results and corrections

Published because they are the part that makes the positive results mean anything:

- Software prefetch was implemented, measured at a 5.9 % regression, and abandoned.
- Two command-stream guard formulations for the span-selection defect failed: the runtime refuses
  `view.load` in a portable command schedule. The fix moved into the kernel, not the schedule.
- A window claiming "4x184k deterministically fails registration on a memory ceiling" was corrected
  after re-reading its own artifacts: the arms carried labels that disagreed with the depths they
  ran, and the failure was a request-time disconnect after which the service genuinely did need a
  restart. Both the claim and the correction are in the record.
- The profiler truncates at 32 captured rows per profile, which made per-launch timing for the
  norm/conv family unmeasurable. Recorded as not measurable, with the two routes that would fix it.

## Reproducing

```bash
# the harnesses are standard-library Python and shell
python3 tools/throughput_ladder.py --help
bash tools/c2/<window>/card/scripts/soak_round.sh   # per-window; see each brief
```

Each brief states its gates, its shapes, the program hash it requires, and refuses to run against a
different one. Re-running on hardware needs the same model, the same SDK build and a `gfx1201` card;
the environment is described per window rather than assumed.

**Sampling profiles.** The protocol pins `temperature 1.0, top_p 1.0, top_k 20`, chosen deliberately:
`temperature 0` is forbidden, and `top_k` 20 versus 50 is a measurable throughput difference (69.5 vs
56.6 tok/s in one measured comparison). Results recorded under other settings say so in their own
section; nothing is silently normalised to the current standard.

## Limitations

- **Public history is a single export commit.** Pre-registration happened in the internal development
  tree, dated in the briefs themselves; a reader cannot independently establish that chronology from
  this repository's git history. Future windows are being moved to timestamped public manifests.
- Host paths and machine names are replaced with placeholders at export time; the harnesses therefore
  need their roots configured rather than hard-coded.
- Numbers here are from one card and one model. They are engineering findings, not benchmarks of the
  ecosystem.

## Related projects

| project | responsibility |
|---|---|
| [WaveTheorem](https://github.com/17-of-12/wavetheorem) | formal kernel semantics and certificates |
| [loom-optimized](https://github.com/17-of-12/loom-optimized) | Loom-side porting and optimisation |
| [report-001](https://github.com/17-of-12/report-001), [report-002](https://github.com/17-of-12/report-002) | agent engineering records from the same environment |

## Contributing

Issues are the right place for a correction, a missing qualifier, or a request for a raw capture. If a
number here cannot be reproduced from the material provided, that is a defect in this repository and
should be reported as one.

## License

MIT for the text, harnesses and records in this repository — see [LICENSE](LICENSE) and
[NOTICE](NOTICE) for the split between original work and upstream material. Model weights and the
deployed program bytes are not distributed here.

Developed by 17 of 12 Research.
