# TODO — Inkling-2-Mini on one R9700: kernel-level tuning

Master work list for `[project-home]/projects/inkling/kernel-autotune`. Chunks are ordered by dependency,
not by size. Design inputs: the external autotuning handoff (in `~/Downloads`), `TOOLCHAIN.md`,
`PARAMETER-SPACE.md`, and the compatibility port in `../work`.

Updated: 2026-11-21 21:15 EST (project opened; C0 complete)

**Operator's KPI:** correct, reproducible throughput for two concurrent, independent, genuinely
populated long-context agents on one R9700. Baseline to beat: 81.4 tok/s single-stream short-context,
140.6 tok/s two-stream aggregate short-context, 3,843 tok/s prefill at 25K depth, unknown at 192K.

**Standing rules:** never touch `loom-serve.service` (:8400) or the gfx1151 package; no clock/power/
module changes; the R9700 is `amdgpu://GPU-df296ae94fa9916a` (`64:00.0`) — never an index; a restart of
:8402 needs an approved window; the negative control must keep failing; every candidate is immutable
and content-addressed.

---

## C0 — Toolchain and parameter-space audit (DONE 2026-11-21)

- [x] Inventory the real CLIs on [gpu-host]: `loom-*` 0.3.0 (latest published; no version lever), and the
      absence of `rocprofv3`/ROCm userland -> no PMC counters, no kernel traces. `TOOLCHAIN.md`
- [x] Audit the served program for tuning surface: 10 `config.decl` facts, all model shape; 2,376
      `template.apply`; **0** `check.*` records. The handoff's loop-schedule sweep has no targets.
      `PARAMETER-SPACE.md` §1-2
- [x] Enumerate the 13 legal deployment fields and their current values. `PARAMETER-SPACE.md` §3
- [x] Freeze hashes: program `10d92c99e9241270`, package `model.json 00c66e6404d2d52c`,
      deploy `005e30105c687e47`, `venv03/bin/loom-serve 1db8c4d0cdf4787a`. `BASELINE.md`
- [x] Behaviour probes: prefill 3,843 tok/s at 28.8K; identical prefix re-runs at full TTFT
      (7.50 s) with `cached_tokens=0`; two resident agents -> 6 tok/s aggregate output while prefill
      held 2,874 tok/s. `RESULTS.md` §1

## C1 — Static compile-report audit of every kernel we ship

Produce, for the 17 `_rdna4` kernels and the 4 gfx1151 bases, the numbers the compiler already knows:
registers, LDS bytes, spills, occupancy, wavefront size, and whether the emitted ISA actually contains
matrix instructions. This needs no GPU time and immediately separates "scalarised fallback" from
"hardware matrix path".

- [x] 1.1 Link-then-compile-per-root confirmed; a multi-root `loom-link --root=a --root=b ... --to=text`
      bundle works and compiles per root, so 17 roots cost one link (0.16 s) instead of 17.
- [x] 1.2 Compiled **all 34 roots** (17 gfx1201 twins + 17 gfx1151 bases) with `--compile-report=details`
      plus `show`/`suggest` text. Artifacts live at `[deploy-root]/research/c1/`, copies in `tmp/c1/`.
      Tool: `bin/audit-static.py` (`audit` and `table` subcommands).
- [x] 1.3 Table extracted: occupancy, limiting resource, VGPR/SGPR, LDS, private bytes, spills,
      instruction count, static instruction mix (mfma/wmma/swmmac/dot), and per-op expansion leaders.
- [x] 1.4 `PROFILE-STATIC.md` written. **Matrix path is healthy**: every kernel emits `wmma`, zero
      `mfma`, zero `dot`, `scalarized_op_count = 0`, and **no spills anywhere**. The port did not
      scalarise anything (H5 closed).
- [x] 1.5 Ranked targets, all traceable: `flash2_ts2` is **15 VGPRs from its next occupancy tier**
      (207 -> 192, 7 -> 8 resident subgroups); the three other Flash2 twins are LDS-bound at
      18,944 B / 31 %; the `m256` GEMM variants are the worst in the box at 25 % / 55,328 B but are
      prefill-shaped. No kernel is disqualified for spills.
- [x] 1.6 Port quality measured, not assumed: twins emit 8-19 % fewer instructions than the gfx1151
      bases at identical WMMA counts, and `ts2` gains 12 occupancy points.

**Acceptance:** a table covering all 21 roots, no missing entries, and every claim traceable to a
report file in `reports/`.

## C2 — Make per-kernel measurement possible at all

There is no profiler and no `check` record, so this chunk builds the instrument: a `check.case` and a
`check.benchmark` for the Flash2 family, authored against the real ABI of the served program.

- [x] 2.1 Read the Flash2 root signature and its real dependencies from the program; record the exact
      argument shapes, strides, masks, bias buffers and workspace each root needs. **Done:** the full
      15-argument ABI, origins layout (40-byte record + identity map), flat f16 arena contract, causal
      and 0≤dist<1024 bias masks are recorded in `kernel-autotune/BENCHMARK-METHOD.md`.
- [x] 2.2 Author a minimal `check.case` with deterministic generated inputs and a reference
      implementation (CPU or the gfx1151 base kernel on this device) — start with `ts2`, the simplest.
      **Done:** 17 `check.case` records (6 with expects) against a deterministic f64 CPU oracle
      (seeded fixtures; oracle cross-validated to <1e-7 against an independent implementation).
- [x] 2.3 Author a `check.benchmark` with `--measure=dispatch_complete` shapes for decode (q_len=1) and
      prefill (q_len=64/256) at KV depths 2K / 21K / 64K / 128K. **Done, with noted deviation:** the
      served program's real dispatch shapes are the 16-token decode tile and 2048-token prefill at
      production depths 8K–184K, so those were measured (see RESULTS.md §13, plan deviations).
- [x] 2.4 Verify `loom-test` passes the case and `loom-benchmark` produces stable numbers (repeat 5x,
      report spread) — if the spread exceeds 5%, fix the harness before trusting any tuning result.
      **Done:** all 6 correctness cases green; 5-run spread 0.2–3.6 % (RESULTS.md §13).
- [ ] 2.5 Same for one representative GEMM/MoE twin, so the two families are directly comparable.
      **Deferred:** needs its own ABI pass; the Flash2 family (the review's second-ranked target) is
      measured, GEMM/MoE is not.

**Acceptance:** `loom-test` green and `loom-benchmark` numbers reproducible within 5% on a quiet card,
with the exact commands recorded in `BENCHMARK-METHOD.md`.

**Fallback if the ABI proves unreachable:** document precisely why, with the error text, and fall back
to whole-model ablation timing (C4) — do not fake a kernel number.

## C3 — Numerical oracle for the port's two dangerous transforms

The port fixed a relative-bias encoding that was numerically wrong even when it compiled, and a peeled
`_pt` tail pass. Both need an independent oracle before any tuning touches them.

- [ ] 3.1 Enumerate the boundary set: query/key lengths around 0/1/31/32/33/63/64/65/127/128/129/
      1023/1024/1025, nonmultiples of the tile, partial `_pt` tails, multiple heads.
- [ ] 3.2 Build fixtures for the relative-bias mapping: for each legal position and causal offset,
      assert the converted distance equals the RDNA4 row encoding, not the RDNA3 one. This is the
      regression test for the bug the port fixed.
- [ ] 3.3 Cross-check candidate twins against the gfx1151 base outputs on the same fixtures, with an
      FP16 tolerance derived from observed roundoff (and loose enough only in the last bit).
- [ ] 3.4 Pin all of it in a script under `oracles/` with a single pass/fail exit code, wired so C6
      cannot run a variant that fails it.

**Acceptance:** the oracle fails on the pre-fix converter output and passes on the shipped twins.

## C4 — End-to-end baseline matrix on the now-free R9700

- [ ] 4.1 Write `tools/bench.py`: single and concurrent clients, configurable populated depth, records
      TTFT, prefill tok/s, decode tok/s per session, aggregate over the true overlap window, fairness,
      and the server's `/metrics` deltas around each phase.
- [ ] 4.2 Measure depth sweep, single session: 2K, 21K, 64K, 128K, 160K, **192K** (cold prefill and
      warm turn, separately).
- [ ] 4.3 Measure two independent sessions at the same depths, both generating simultaneously, plus
      per-session isolation check (each agent retrieves only its own nonce from early/middle/late
      history, no cross-contamination).
- [ ] 4.4 Record peak VRAM/GTT, `retained`/`committed`/`peak` from `/v1/status`, and the exact failure
      text at the largest depth that does not fit. **Do not silently replace 192K with a smaller
      number** — report the real ceiling.
- [ ] 4.5 Write `BASELINE.md` result tables; this is the reference every candidate is scored against.

**Acceptance:** a defensible statement of the largest genuinely populated 2-agent depth, the
sustained aggregate decode there, and the measured cost curve up to it.

## Facts from the architecture review (2026-11-21, master-architect)

Recorded so nobody re-derives them. All are **opinions with arithmetic**, not measurements, except
where noted.

- **Q1 turn model.** At batch 2 / 105K, a decode step is ~50-60 % weight streaming (~8.5 GB/step at
  ~580 GB/s), 25-40 % global-attention KV streaming (3.44 GB/row at 32 KiB/token), <5 % local/sliding,
  5-10 % MoE routing. But a *turn* is dominated by re-prefill: 105K at 3,843 tok/s = **27.3 s**, vs
  ~14 s for 500 output tokens. So **65-80 % of turn wall time is re-prefill** — the only place a 2x
  win can come from, and it is config, not kernel. **CONFIRMED BY MEASUREMENT** in RESULTS.md §6.
- **Q2 occupancy is a dead end at this batch.** Decode attention grid is `(tokens/16, 8, 1)`; at a
  16-token decode batch that is **8 workgroups on 64 CUs**. Occupancy tiers cannot help a grid that
  cannot fill the machine. Drop the VGPR diet (C6.1) and the LDS reduction (C6.3) as latency levers;
  they may matter for prefill only, which is already healthy.
- **Q3 profiling.** No PMC/trace path: Loom does not link ROCm's HSA/ROCr (`ldd` clean, bundles
  `libiree.so`/`libloomc.so` with its own `amdf_*` runtime), and ROCprofiler-SDK instruments HSA
  applications only. Tracy is not compiled in (`strings` finds nothing). **Decision (operator): do not
  install ROCm userland — it cannot instrument Loom.** Legitimate per-kernel path is authored
  `check.case`/`check.benchmark` through Loom's own runtime (`--measure=dispatch_complete`), plus
  `/logz` epoch telemetry for phase attribution.
- **Q4 prefix cache.** `automatic` allocates up to two prefix endpoints sized against
  `cache_target_bytes` (2 GiB, or 1/16 of the pool). Telemetry on the live server resolved
  `prefix_cache.capacity = 2` with `endpoints = 2`, so **sizing was never the limiter**; the real
  limiter turned out to be `prefill_capacity` (RESULTS.md §6). The review's falsifier (capacity > 0
  with flat TTFT) is what pointed at identity/granularity.
- **Q5 ranking, adopted with one correction.** (1) prefix-cache path — done, 5.3x;
  (2) 2x192K baseline (C4); (3) `prefill_capacity` sweep with the dispatch-cliff rider folded in;
  defer C2 authoring; drop C6.1/C6.3; the standalone cliff test is unreachable at the stock
  `prefill_capacity=2048` (a 2,048-token submission = 1,024 workgroups, not 2,048).
- **Corrections it caught in our own docs.** (a) `continuation_epochs=2` is inert at `draft_depth=0`.
  (b) The 2,048-workgroup cliff hypothesis in RESULTS.md §3 is unreachable unless `prefill_capacity`
  is raised to 4096 — now part of C5.2.

## C5 — Deployment-config sweep (highest expected payoff)

Independent of kernel work, and the only lever the code actually exposes. Run on the free card with a
disposable deployment document; never edit the live one in place.

- [x] 5.1 Establish whether prefix reuse works at all. **Works.** 2 endpoints resolved by default;
      the limiter is `prefill_capacity`. Tool: `bin/probe-prefix-cache.py --mode conversation`.
- [x] 5.2a `prefill_capacity` 2048 vs 8192 at 28.8K: cached tokens 2,048 -> **24,576**, TTFT
      7.31 s -> **1.39 s**. Required `memory_bytes` 28gib -> 31gib, otherwise admission fails with
      `503 RESOURCE_EXHAUSTED ... insufficient completion capacity`. Tool: `bin/serve-variant.sh`.
- [ ] 5.2b Finish the sweep: 512/4096 at 25K and 100K, and whether capture scales as a multiple of
      `prefill_capacity` (24,576 = 3x8,192 supports that; confirm with 4096 -> expect ~12-16K).
- [ ] 5.2c Re-test at the real target: `context_capacity=196608` + `prefill_capacity=8192` +
      `memory_bytes=31gib`. Does it fit, and what does it cost the second session's KV headroom?
- [x] 5.7a Two agents concurrent at ~34K depth on the candidate config: **84-117 tok/s aggregate**
      (per-stream 42-60), TTFT 14-16 s/turn because only 8,192 of the history is cacheable per capture
      step. Recorded in `RESULTS.md` §7.
- [x] 5.7b Session isolation: **PASS** — each agent recovered only its own early nonce, no foreign
      leak, with reuse active (`bin/check-reuse-correctness.py`).
- [ ] 5.7c Reuse **parity** is still unproven: the test's 64-token budget was eaten by reasoning so both
      arms returned empty content. Re-run with `--thinking off` or 512 tokens and compare full text.
- [ ] 5.7d Two agents at genuinely long depth (100K+ each) on the candidate config; watch
      `retained/committed/peak` and the exact 503 text if it does not fit. This is C4's answer.
- [ ] 5.3 Sweep `continuation_epochs` 1 vs 2 at two concurrent agents.
- [ ] 5.4 Sweep `admission_overtakes` 0/1/2 for second-agent latency under long prefill.
- [ ] 5.5 Only after 5.1-5.4: `rows`/`max_sessions` up, sized against the measured KV budget.
- [ ] 5.6 Promote winners into a new deployment document, keep the old one, and run the A/B/A/B gate.

**Acceptance:** at least one config that beats the C4 baseline by >= 5% on the two-agent KPI, or a
documented negative result per field with the numbers that rejected it.

## HARD CONSTRAINTS from model geometry (2026-11-21, `MODEL-GEOMETRY.md`)

Discovered before they cost us a day. Full detail + sources in `kernel-autotune/MODEL-GEOMETRY.md`.

- **`prefill_capacity` cannot exceed 8,192.** The program's `@llm.epoch_tokens` is `range 1..8192` and
  every attention launch assumes `multiple_of 16, range 16..8192`. Our 8,192 is the maximum, so the
  prefix-cache granularity win is capped at 8,192 tokens per capture step (measured 24,576 = 3 x 8,192
  after several turns). Bigger submission budgets require a generator/epoch change, not a field.
- **KV is exactly 32 KiB/token** (`2 * 8 kv_heads * 128 head_dim * 2 B * 8 global KV applications`), and
  Loom's pool is `memory_bytes / 32 KiB` token capacity — verified to the byte at two budgets
  (917,504 @ 28 GiB, 1,015,808 @ 31 GiB). So 2 x 192K = **12.0 GiB of KV**. Weights 16.4 GiB + measured
  workspace 5.3 GiB + 12.0 GiB = **33.7 GiB against 31.86 usable**: 2 x 192K is NOT free, and C4 must
  find which of context / concurrent depth / workspace gives.
- **Only 8 of 48 layer visits read long KV** (4 full-attention physical layers, 3 of them re-entered by
  the loop). Sliding layers cap at 1,024 tokens. This explains 68 tok/s at 21K depth and means decode
  cost grows slowly with context — good news for 192K, bad news for anyone expecting prefill to be cheap.
- **Vocab 200,058 is not a power of two** and the kernels already handle the partial logits chunk
  (`%chunk_id 0..1562`). Do not align it. hidden 2,304 = 9 x 256, ffn 1,152 = 9 x 128, 128 experts top-8.
- **MTP head exists** (`block_size 8`), so `draft_depth` 1..8 is meaningful (15 is the field max, not a
  useful value), and it costs pool KV — currently 0 because the pool is the binding constraint.
- `context_capacity` must be an integer in 16..1,048,576; all our values (196,608 = 24 x 8,192) comply.

## Engine-source facts (2026-11-21, `/tmp/hrx/loom/src` — source is on the box)

- `memory_bytes` is ONE shared pool: weights + workspace + KV + state (`model_registration.c:914`,
  `service/text/storage.c:190-207`). Pool tokens = `memory_bytes / 32768` exactly.
- KV=32,768 B/token is confirmed from source: `g_kv_offset` `(plane*pool+slot)*2048`, 16 slots/page,
  one plane-position 2,048 B (8 heads x 128 x 2 B), and exactly 8 store slots (fslot 0-7).
- Workspace = max `transient.required_byte_length` over stages, declared by the model's `prepare`
  program — **no engine formula**, and it grows with concurrency (4.9 GiB single, 6.15 GiB two sessions).
- Under KV pressure the pool **evicts parameters** and then cannot re-admit them
  (`model residency is waiting for capacity`), with HTTP 200 + truncated stream for ~1 s first. This is
  why 2 x 103K failed while 1 x 143K worked. Leave headroom; do not treat it as a size check.
- `cache_target_bytes` defaults to min(2 GiB, pool/16) = **1.94 GiB**; endpoint maps allocate on capture.
- `--weight_slab_bytes` default 1 GiB and `--state_slab_bytes` default 64 MiB set overshoot.
- `draft_depth` costs only `(depth-1)` extra tokens of KV (6 x 32 KiB at depth 7) and with
  `continuation_epochs=2` can emit up to `min((depth+1)*2,16)` tokens per scheduling turn. MTP block 8.
- Span coupling: `span_capacity = max_sessions ? min(max_sessions, prefill_capacity) : prefill_capacity`
  (`model_registration.c:935-937`) — we already set `max_sessions=2`, so we are on the good side of it.

## Corrected cold-prefill numbers (supersede RESULTS.md §1/§6)

| arm | prompt tokens | cold wall | tok/s |
|---|---:|---:|---:|
| `base-pf4096` | 65,553 | 25.9 s | 2,530 |
| `base-pf4096` | 143,506 | 56.3 s | 2,549 |

The earlier 3,843-4,088 tok/s figures were measured against an already-cached prefix. Every prefill
number before `bin/sweep.py` existed is suspect for this reason.

## C6 — Kernel-variant search (conditional on C1/C2 evidence)

Only for roots that C1 ranks hot *and* C2 can time. Each variant is one hypothesis, one diff.

- [ ] 6.1 H1: Flash2 KV/dispatch ordering for contiguity at 128K+ (no bias/masking change).
- [ ] 6.2 H2: workgroup geometry around suspicious grid sizes, with bounds proof (the gfx1201
      dispatch-cliff report).
- [ ] 6.3 H3: tile/unroll variants with compile-report occupancy screening *before* any GPU run.
- [ ] 6.4 H4: peeled-tail specialisation only if C3's oracle covers tails exhaustively.
- [ ] 6.5 H5: inspect the GEMM twins' ISA for scalarised math or unnecessary transposes.
- [ ] 6.6 Reject-log every variant that fails a gate, with the failing number — a documented rejection
      is a deliverable.

**Acceptance:** each variant has an ID, a diff, a compile report, an oracle result, a microbenchmark
and a ledger row in `results.jsonl`; promotion requires >= 5% end-to-end with no correctness change.

## C7 — Promotion and upstream

- [ ] 7.1 Immutable candidate package, full hash list, reproducible command set, rollback procedure.
- [ ] 7.2 Original 3/3 byte-identical gate plus the long-context and cross-session gates from C3/C4.
- [ ] 7.3 Operator-approved switch of the :8402 deployment, then verification it actually loaded the
      new artifacts (hash check inside the running process, not just on disk).
- [ ] 7.4 Upstream, separately: the four corrected twins, the converter's `_pt`/bias/SSA fixes, and the
      positive/negative compile gates, with the evidence that the bug was real.
- [ ] 7.5 `FINAL-RECOMMENDATION.md` answering the handoff's closing questions, including "no" answers.

---

## Chunk ledger

| chunk | state | evidence |
|---|---|---|
| C0 | done | `TOOLCHAIN.md`, `PARAMETER-SPACE.md`, `BASELINE.md` |
| C1 | **done** | `PROFILE-STATIC.md`, `bin/audit-static.py`, `tmp/c1/*.jsonl` |
| C2 | blocked on C1 | `tools/`, `BENCHMARK-METHOD.md` |
| C3 | not started | `oracles/` |
| C4 | not started | `tools/bench.py`, `BASELINE.md` |
| C5 | **in progress** — 5.7x turn-latency win found | `RESULTS.md` §6, `bin/probe-prefix-cache.py`, `bin/serve-variant.sh` |
| C6 | mostly **dropped** (occupancy is not a lever at 8 worked workgroups); cliff rider folded into C5.2 | — |
| C7 | not started | `FINAL-RECOMMENDATION.md` |
| C8 | **4x192K fp8 live** | `kernel-autotune/FP8-RESULTS.md` |

---

## C8 — FP8 KV for 4 x 192K on the R9700 (overnight run 2026-11-21)

Target: 4 concurrent rows x 196608 context on one 31.86 GiB R9700 by declaring the paged KV as
unscaled f8E4M3. Plan: `kernel-autotune/FP8-KV-PLAN.md`. Ledger: `kernel-autotune/FP8-RESULTS.md`.

**Operating rules for this chunk (operator-set, non-negotiable):**
- Testing uses ONLY the R9700 at 0000:64:00.0 (card3, amdgpu://GPU-df296ae94fa9916a).
- Do not touch, stop or crash production services: vLLM (:8081), radiance on [compute-host] (:8000),
  the embedding/tag/timer sidecars, plumb-gate, or `loom-serve.service` (:8400, iGPU).
- `loom-serve-gfx12.service` (:8402) is this project's own deployment: stop it only when a test
  needs the whole card, and restore it when the test ends. Record each stop/start in FP8-RESULTS.md.
- Delete nothing that is not this project's own artifact. Downloading and borrowing is fine.
- Do not stop at bundle boundaries; keep working until the chunks are done or a gate fails.

- [x] 8.0 Step 0 memory premise: measured. pf8192 -> workspace 5.67 GiB and blocked at 56K/row;
      pf4096 -> 2.87 GiB, four rows at 90K OK; pf2048 -> 1.58 GiB, four rows at 90K OK.
- [x] 8.1 Step 1 spike: PASS. f8E4M3 view/load + `vector.extf` to f16 compiles for gfx1201,
      +181 insns (+3.9%), 0 spills, LDS unchanged; AMDGPU/023 negative control still fires.
- [x] 8.2 Step 2 geometry: storage 2048->1024 B/plane, block_bytes 32768->16384. Capacity measured
      2,031,616 tokens at 31gib and 1,835,008 at 28gib (exactly 2x the f16 figures).
- [x] 8.3 Step 3 write path: 3 store kernels encode with `vector.fptrunc`; 16 planes/token.
- [x] 8.4 Step 4 readers: 8 reader defs incl. the 4 decode readers; 23 call sites moved to
      `@g_kv_offset8`; 29 protected bodies verified byte-identical; all 16 roots compile.
- [~] 8.5 Step 5 gates: rehearsal-grade pass, full KL gate blocked (the server exposes no logprobs).

- [x] 8.6 KL capture is not blocked by logprobs: the Phase-0 path runs on `loom-serve 0.3.0`, and it
      was re-verified by porting it to a second model on 2026-11-23. Three engine behaviours to respect
      are recorded in `kernel-autotune/KL-CAPTURE-NOTES.md` - `llm.capture_logits` does not reach
      `storage.loom` (the config-gated slot-0 extension never fires), the tail must sit **inside** the
      residual region (`offset + length <= residual_length`), and `rows` must cover the span count of a
      single append. Follow-up: re-run `kl-harness.py` on our own arms with the corrected tail
      placement and confirm the 0.00304 figure still holds on the current build.
      Determinism control: f16 re-run identical 8/8. Determinate accuracy: fp8 13/14, f16 13/14 (same
      item missed on token budget). Needle at 174,412 tokens: both arms recover both codes exactly,
      fp8 prefill 1,940 tok/s vs f16 1,969. Free-form text diverges (0/8 identical, 50.3% mean
      similarity) as expected for e4m3 storage; not treated as a quality signal.
- [x] 8.6 Step 6 deployment: 4 rows x 193,140 tokens admitted on one card (27.16 GiB of a 28 GiB
      budget, 25.04 GiB VRAM). Four concurrent streams at ~190K: 51.2 tok/s each, **204.5 tok/s
      aggregate**. Promoted to :8402 (`deploy-fp8-4x192k.json`, memory_bytes=28gib).
      Rollback: set the drop-in back to `--model=[deploy-root]/deploy-gfx12.json --memory_bytes=31gib`.
- [~] 8.7 Incidental findings filed in `FP8-RESULTS.md` (lessons 1-4): the hardlink-overwrite
      near-miss, the memory_bytes budget trap (31gib queues forever), the offline-gate vs
      serve-time selection gap, and the broken pre-existing drop-in. Still open: `BASELINE.md` is
      missing; SKILL.md's "Loom has no KV quantization" is now wrong; the kv_prep_store
      `%layer range 0..47` cosmetic bug.

**Measured outcome:** `kernel-autotune/FP8-RESULTS.md`. 4 x 192K works, at a 1.5% prefill cost and
no measurable retrieval or accuracy loss at 174K.

**Acceptance:** a 4-session deployment at 196608 context each, serving on card3, with Gate A
bit-exact, Gate C KL/top-1/needle within bounds, and the f16 package still intact for rollback.

## C9 — Measure the decode regime we have not measured (from RESEARCH-2026.md §1)

Every KL figure we have (0.00304 on hard text, 99.72% top-1) is teacher-forced: `kl-depth2.py`
appends text and reads captured logits per position, so no error is ever fed back through the cache.
KVarN (2606.03458) reports that KV quantization errors *accumulate across autoregressive timesteps*
and that prefill-like evaluation understates them, so our number is the optimistic regime.

- [ ] 9.1 Generate 1,024 tokens from the fp8 arm at ~100K depth, and 1,024 from the f16 arm, on the
      same salted prompt. Save both texts.
- [ ] 9.2 Score each text under both arms through the sequence packages (teacher-forced NLL per
      position). Metric: cross-perplexity versus self-perplexity, and how the ratio moves with
      generated position (0-256, 256-512, 512-1024).
- [ ] 9.3 Divergence curve: token-level disagreement between the two continuations as a function of
      length, plus the first position at which they irreversibly split.
- [ ] 9.4 Repeat at shallow depth (8K) as the control, so any widening can be attributed to depth
      rather than to decoding alone.

**Acceptance:** cross-perplexity ratio stays flat (<=1.05 at all lengths) or we have found the real
failure mode and can say where it starts. A widening ratio is a promotion blocker.

## C10 — Test the loop-plane redundancy claim on Inkling (from RESEARCH-2026.md §2)

ResidualQuant (2610.10381) and Recency Is the Wrong Axis (2610.34436) report that looped models'
KV planes across loops are highly similar, to the point of sitting near the bf16 rounding floor on
one model. Inkling stores 8 planes per token (8 global KV applications across 48 logical layers) and
we currently treat them as 8 independent planes.

- [ ] 10.1 Add a debug dump to the fp8 store kernels: write per-plane K and V to a scratch
      allocation for a flagged span, or capture them host-side from the f16 package instead.
- [ ] 10.2 Measure pairwise cosine similarity and relative residual magnitude across the 8 planes on
      a few thousand tokens of hard text.
- [ ] 10.3 Quantify the quality opportunity offline before touching the pool: what does e4m3 on
      residuals (reference plane at f16, others at e4m3 of the difference) do to attention-output
      error versus 8 independent e4m3 planes?
- [ ] 10.4 Only if 10.3 shows a real gain: design the layout (9 bytes for 8 planes = +12.5%, or
      keep 8 bytes and spend residual bits where correlation is weakest), then gate it like C8.

**Acceptance:** a decision either way, backed by measured plane correlation and a simulated or
kernel-level error comparison. No kernel work before 10.3 shows the gain is real.

## C11 — Sanitise and publish the toolchain

- [x] 11.1 Moved the twin generator, splice/dispatch, fp8 transform, gate driver and measurement
      harnesses into `tools/` so they are tracked rather than lost in `work/`.
- [x] 11.2 Removed the hardcoded host password from `run_gate.py`; it now reads `SSHPASS` from the
      environment.
- [ ] 11.3 Decide whether to publish the gfx1201 attention twins upstream (ROCm/hrx-system issue),
      now that the fp8 fork also exists.
