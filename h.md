# Handoff: Inkling-2-Mini on one R9700 — decode-attention kernel project

Prepared 2026-11-23. Review request: opinions, findings and concrete experiments. Credentials, model
weights, compiled binaries and caches are deliberately excluded. Fixtures are excluded but fully
reproducible (seed 20260215, see `harness/fixtures25.py`).

## The system (all measured on the box, not estimated)

| | |
|---|---|
| model | Inkling-2-Mini, 26.4 B total / ~3.4 B active, looped MoE: 128 routed experts top-8, hidden 2304, intermediate 1152, 24 physical layers with the middle 12 looped 3x = **48 layer evaluations per token**, of which **8 are full attention** (slots 5,11,17,23,29,35,41,47) and 40 are sliding-window 1024 |
| attention shape | 8 KV heads x head_dim 128; vocab 200,058 |
| weights | UD-Q4_K_XL, 17 GB, resident |
| GPU | one Radeon AI PRO R9700 (gfx1201, RDNA4, 64 CU, 32 GB, ~643 GB/s, clocks at max DPM under load) |
| engine | Loom (custom compiler/runtime, own AMD runtime, no ROCm). Dispatches on its own KFD user queues, so rocprofv3 cannot see it |
| KV cache | our fp8 e4m3 fork: **16 KiB/token**, 4 rows x 196,608 context in a 28 GiB pool |
| production | `loom-serve-gfx12` on :8402, prefix cache on, `draft_depth=0`, `prefill_capacity=4096`, `max_tokens=32768` |

Production performance: decode 71.4 tok/s at 256 tokens and 68.0 at 1,500 (sampling `temperature 1.0,
top_p 1.0, top_k 20`, fixed seed); ~29 ms/step at 184 K depth. Cold prefill 4,741 tok/s at 33 K down to
2,297 tok/s at 184 K. Four concurrent 196,031-token prefills admitted at 23.5 GiB. Prefix cache takes a
repeat turn at 184 K from 196 s to 1.7 s (182,271 tokens cached). Quality: fp8 KV vs f16 KV KL 0.00304
nats on 184,000 tokens of hard text, top-1 agreement 99.72 %, vs llama.cpp's e4m3 0.00387 / 98.38 %.

## The measurement capability (new, and the reason this handoff exists)

This project carried a false assumption for two days: "no profiler exists, per-kernel time is
unmeasurable". It is wrong. `loom-benchmark` writes IREE HAL **IRPF** profile bundles, and with
`--profile-final-batch=true --batch-size=1 --input-ring-count=1` it decodes **per-dispatch device
timestamps** (`profile_replay.dispatch_timing.dispatch_distribution.duration_ns`). Host wall clock
(`operation_timing_ns`) agrees within 3–5 %.

Hardware counters do **not** work: `--profile-data=counter-ranges` returns
`profile.c:633 UNIMPLEMENTED; unsupported GPU profiling data families 0x400`. Occupancy therefore comes
from compile-report residency constraints, which is a *modelled* bound, not measured wave occupancy.
Treat any occupancy claim in these notes accordingly.

## The kernel in question

`g_ink_attn_split_span` — the production decode-attention kernel (dispatch at t<64; the tiled
`flash2_*` kernels only run at t>=64, i.e. prefill).

- Launch: `workgroups(spans, 8 KV heads, 64 key splits)`, **96 threads** (3 waves) per workgroup. At
  decode, spans=1, so **512 workgroups** — which fits inside the 768-workgroup resident capacity in a
  single wave. Parallelism is not the constraint.
- Compile report: 1,395 instructions, **0 B LDS, 0 wmma**, 148 VGPR (peak 163), **no spills**,
  9/16 subgroups per SIMD (56 %, VGPR-limited, 4 VGPR from the next tier).
- Inner loop: per-lane streaming fp8 loads (`vector<4xf8E4M3>`), `extf` to f16, a 4-fmac dot plus a
  6-instruction DPP butterfly reduce for QK, then a scalar online-softmax update. No matrix instructions
  at all.
- Key walk: `[key_low, pos_last]` in 32-key tiles, ~184,000/64 = 2,875 keys per workgroup at 184 K.

**Device timings, one dispatch per sample, 5 replays per point, quiet card.** These were measured on
the **fp8** program that production actually serves (`llm.fp8.loom`, sha256 d30ae3eb..., 150 `f8E4M3`
references), with a dtype-exact oracle. An earlier version of this handoff quoted f16 numbers; that was
an error, and `METHODOLOGY.md` records it.

| depth | span length | device p50 | spread | GB/s vs fp8 unique-byte floor |
|---:|---:|---:|---:|---:|
| 8,192 | 1 (production) | **0.106 ms** | 0.104-0.107 | 158.8 |
| 8,192 | 16 | 0.844 ms | 0.831-0.863 | 19.9 |
| 184,000 | 1 (production) | **2.455 ms** | 2.446-2.493 | 153.5 |
| 184,000 | 16 | 16.573 ms | 15.993-16.793 | 22.7 |

`combine` is gated but not yet in the timing sweep; it measured 0.029 ms per launch on the f16 program
and is not material here.

**Roofline, computed from the dtype.** One layer at 184K reads 8 KV heads x 128 dims x 2 planes x
1 byte x 184,000 = **359.375 MiB**, which is **0.586 ms** at 643 GB/s. At 2.455 ms the kernel achieves
153.5 GB/s, ~24% of peak.

**The decisive observation: the kernel is not bandwidth-bound.** Halving the KV bytes (f16 -> fp8) at
184K, length 1, changed the time from **2.568 ms to 2.472 ms (-3.74%)**, measured paired in one runner
with byte-identical fixtures. (An earlier revision quoted 2.571 -> 2.455 as 3.7%; that pair is actually
4.51% and mixed two different runs, which is the exact error class METHODOLOGY.md exists to prevent.)
A bandwidth-bound kernel would have nearly halved. What that does **not** establish is *which* non-byte
resource binds: fp8 and f16 issue the same number of load instructions (a 4-byte lane load versus an
8-byte one), so this test is equally consistent with load latency, address generation, weak
memory-level parallelism, and ALU issue. The ablations below separate them, and they say the load path
dominates - not the exponential, and not simply "instruction work per key".

**Depth accounting, done as a delta** (an earlier version of this document compared an absolute time to a
delta and invented a contradiction): `8 x (2.455 - 0.106) = 18.8 ms` for the eight full-attention
layers, against a measured end-to-end depth delta of **14-16 ms** at top_k 20. Attention therefore
accounts for the whole depth-dependent decode cost, slightly more than the end-to-end delta reports.

Known measurement limits, stated so they are not over-read: each `profile_replay` is a single profiled
execution, so these are medians of 5 single-sample replays rather than per-dispatch distributions;
hardware counters are unavailable on this driver (`UNIMPLEMENTED ... families 0x400`), so occupancy is
modelled from the compile report, never measured.

## Two candidate rewrites, already assessed internally

The kernel is per-lane streaming. The tiled `flash2_partial`/`ts2` family (18,944 B LDS, wmma,
bank-padded 32x136 f16 K tile + 128x40 V-transpose) is used for prefill only. Note the f16 decode kernel
was *already* per-lane streaming before the fp8 fork, so this is a port, not a restoration.

- **Option A — tiled wmma reader with fp8 dequant on LDS fill.** LDS 18,944 B (or 14,592 B if K stays
  fp8 in LDS), ~190–215 VGPR, residency ~6–8 workgroups/CU. Claimed direction: 0.377 GB issued per
  launch instead of ~4.5 GB, ALU floor ~0.1–0.2 ms instead of ~4.6 ms.
- **Option B — keep streaming, hoist KV into LDS/registers once per workgroup** and reuse across the
  group's tokens. Register arithmetic is bad (16 token states + 16 bias vectors ⇒ ~330–380 VGPR ⇒
  occupancy collapse), LDS hoist keeps the scalar ALU chain.

Internal estimate for A: 2.568 → ~0.7–1.0 ms per layer, i.e. step 29 → ~20–22 ms (~1.3–1.45x), superseded by the measured 1.789 ms. We have
not written it.

## Ablations: what actually binds, and the cheap win

The V2 review rejected our "ALU-bound" claim as unsupported, and the rejection was correct: fp8 and f16
issue the **same number of load instructions** (`vector<4xf8E4M3>` is 4 B, `vector<4xf16>` is 8 B), so
halving bytes could never move an issue-bound kernel, and a 3.7% delta is equally consistent with load
latency or weak memory-level parallelism. We stopped arguing and ran five variants of the kernel, all at
184,000 depth, length 1, launch shape and ABI unchanged, 5 device samples each, paired baseline first
and last (baseline drift 0.04%):

| variant | device p50 | vs baseline | reading |
|---|---:|---:|---|
| A baseline | 2.4593 ms | - | |
| B minus the online-softmax chain | 2.3671 ms | -3.7% | the softmax chain is nearly free |
| C minus the dot/reduce/rel-bias | 1.2859 ms | -47.7% | the dot is the largest single ALU term |
| D synthetic K/V, no arena reads | 0.8264 ms | -66.4% | the load path dominates |
| E software prefetch of the next page | 2.6037 ms | **+5.9%** | worse; more issue work than it hides |

B, C and D are diagnostic only and are never promotable - their check files deliberately omit output
expectations and every record is stamped `diagnostic=true`. Their deltas are **role-bounds, not a
decomposition**: removing work re-schedules the surviving IR, so they do not add up.

So: the arena loads, the page-table indirection and the e4m3 decode account for about two thirds of the
time; the dot chain is the biggest arithmetic term; the online-softmax math is 3.7%. At 153 GB/s the
kernel uses about 24% of this card's 643 GB/s (MCLK 1,258 MHz, 16 bits, 256-bit bus, read from the DPM
table). Load-path latency and address indirection, not byte volume and not the exponential, are the
problem.

**The cheap win we did not expect.** Specialising for span length 1 - no algorithmic change, just
removing the three inactive token groups' accumulators, branches and control flow - measured
interleaved against baseline in one session:

| build | device p50 | vs baseline | VGPR | modelled residency |
|---|---:|---:|---:|---:|
| baseline | 2.463 / 2.468 ms | - | 148 | 56% |
| `_l1` specialization | **1.789 / 1.766 ms** | **-27.4% / -28.5%** | 64 | 100% |

Oracle-exact on all 10 replays. Projected per step: (2.463 - 1.789) x 8 layers = **5.4 ms** off the
~29 ms deep decode, so about **23.6 ms/step, ~1.23x end to end**.

That result also closes the tiling debate for decode: removing the entire dot buys at most 47.7%
optimistically, while a zero-math specialization already takes 27.4%. A 16-row wmma query tile would
have to beat that with only ~3 live GQA query rows to fill at length 1. Tiling belongs in prefill.

## What we would like you to do

1. **Attack the load path, which is 66.4% of the time.** Two mechanisms we first suspected are wrong,
   and we would rather say so than have you re-derive it: the page-table lookup is **already** hoisted to
   once per 16-position page slice (`g_kv_offset8` is called outside the per-key loop, and the kernel
   adds `j * 1024`), so there is no per-key lookup to remove; and 32 lanes x 4 FP8 bytes is a
   contiguous **128-byte wave-wide load**, not a half-filled transaction - coalescing is a wave
   property, not a per-lane one. So what is left: (a) a dependent chain of address computation feeding
   each load, (b) only 512 workgroups = 1,536 waves over 256 SIMDs, i.e. **6 waves per SIMD against a
   residency ceiling of 9**, leaving little slack to cover a long-latency fetch, (c) the e4m3 decode on
   the fill path, and (d) whether the three GQA waves sharing one KV head could reuse each other's loads
   through LDS, accepting the barrier cost. Which of those would you test first, and what would the test
   look like?
2. **Judge whether the `_l1` specialization is safe to promote.** It passes the oracle on our fixtures (three approximate checks per replay at atol/rtol 0.005 - not bitwise)
   (span length exactly 1, identity page map, layer 0, single span). What would you require before it
   serves production traffic: which cases, which invariants, and does dropping the three inactive token
   groups change any behaviour under the combine/sink contract?
3. **The 18.8 ms versus 14-16 ms gap.** 8 x (2.455 - 0.106) = 18.8 ms of depth-dependent attention by
   device timing, against a measured 14-16 ms end-to-end depth delta. Our fixtures are single-span,
   single-row, identity-paged; production is 4 rows with paged KV and a prefix cache. Which of those
   differences would you expect to move it, and what measurement would settle it without taking the
   production server down?
4. **Rank the remaining levers** for an end-to-end target of a lower deep-decode step at 4 x 196K:
   the load-path rewrite above, a split-count sweep (32/64/128 - note the 6-of-9 wave occupancy),
   blockwise softmax (3.7% of the time today, so probably not), and the MoE/projection kernels which
   are the unmeasured remainder of the step.
5. **Tell us what guardrails we are still missing.** `METHODOLOGY.md` lists seven measurement errors,
   all one failure class, and the harness now fails closed on dtype provenance, replay validity and
   service restoration. We would rather find the eighth here than in production.

## What is in the archive

```
docs/               METHODOLOGY.md (read this - six measurement errors and the guardrails now in
                    place), RESULTS.md (13-18 are the kernel measurements), KERNEL-SPEC.md,
                    DECODE-ATTN-BOTTLENECK.md (compiler audit of this kernel), BENCHMARK-METHOD.md,
                    PROFILE-STATIC.md, MODEL-GEOMETRY.md, TOOLCHAIN.md, FP8-RESULTS.md, FP8-KV-PLAN.md,
                    STATUS.md, SKILL.md
kernels/            the f16 tiled twins (flash2_ts2, flash2_partial, flash2_swa) and their _rdna4
                    gfx1201 variants - the reference implementations for Option A
harness/            fixtures25.py (deterministic fixture generator, seed 20260215, e4m3fn codec for
                    fp8), gen_checks25.py (check.case + check.benchmark emitter, dtype-aware),
                    build_module25.py (assembles a standalone module from a served program),
                    measure_span.py (the gated measurement harness: provenance, deltas, dtype bytes),
                    verify_dequant.py (numeric dequant gate), make_table.py
evidence/           profiling JSONL from the length sweep and the earlier runs, loom-test logs,
                    compile reports (JSON) for the attention kernels
skills/             loom-skills (the official Loom agent skills, text only)
```

Not included: model weights, compiled binaries, the 2 GB of generated fixtures (regenerate with
`C25_DEPTHS=8192,184000 python3 fixtures25.py <outdir>`), credentials.

## Requested output

Prioritise actionable findings over style. For each significant issue: the file and line, the technical
impact, and a concrete experiment or fix. Judge everything against the production target: four
concurrent 196,608-token sessions on one R9700 with fp8 e4m3 KV, served to coding agents.
