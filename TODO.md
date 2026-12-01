# TODO_Loom — Inkling-2-Mini on Loom (R9700, fp8 KV)

## Verbose: [OFF]
Set to [ON] to get running commentary during execution. When ON, the agent appends status lines to the Session Log after each sub-task and writes a Session Summary at the end of every run.

## Operating Rules

0. **Read ~/readme.txt first.** Before doing anything else in any session, read `~/readme.txt`. This is mandatory. It contains environment context, credentials, and critical information needed for the current run. Skip nothing.
1. **One bundle per session.** Pick exactly one bundle from the Active Work Bundles below and complete ALL tasks within it. Do not start a second bundle until the current one is fully done.
2. **Project directory on first grab.** When an item is selected to work on, create (or verify) a subdirectory under `~/projects/` for it. Immediately update this TODO file with the folder path next to the task.
3. **Skill files live in the project directory.** All skill markdown files and associated scripts (`bin/`, `archive/`) are saved inside the project's own directory, not in `~/.pi/agent/skills/`. Example: `~/projects/BIND-DNS-Install/SKILL.md`.
4. **Document VMs immediately.** If a VM is created during work, log its machine name, IP address, and MAC address in the Session Log and in the project's skill file. This information is critical for future sessions.
5. **50-step hard cap.** Each run has approximately 50 steps (tool calls, reasoning turns) before context resets. Count your turns. Save progress to disk frequently — any discovery not written down by step 50 is lost.
6. **Resume from project files.** When picking up an item that already has a directory, read the existing skill file and project contents first to understand where you left off before continuing.
7. **Save early and often.** After each significant discovery or breakthrough, update the skill file immediately. Do not wait until the end of a session.
8. **Verbose mode.** If the `## Verbose` flag below is set to `[ON]`, provide a running commentary during execution. After each completed sub-task, append a brief status line to the Session Log with what was done, any output or errors seen, and what comes next. This gives real-time feedback without waiting for the reclamation agent.
9. **Session summary.** At the end of every run (whether successful or not), write a short paragraph under `## Session Summary` at the bottom of this file describing: which bundle was worked on, what was accomplished, what failed (if anything), and what to do next. This is the primary feedback mechanism for the user.
10. **Write unit tests for projects.** When working on a multi-session project (not a one-off), write unit tests for core logic that can be tested without network access. Save them as `bin/test_<name>.py` or `tests/test_<name>.py`. Run them after any significant code change. At minimum, cover: data transformation pipelines, status/state machine logic, regex patterns, lookup fallback behavior, and HTML/text processing rules.
11. **Tests must pass before deploy.** `pytest tests/` (or equivalent test runner) must return exit code 0 with zero failures before any commit or deploy. No skipping "pre-existing" failures — fix them first. A broken test suite masks new regressions.

## Completed Tasks

### Bundle A — FP8 KV on 4 x 192K sessions (COMPLETED 2026-11-22)
**Project directory:** `~/projects/inkling`
Package-level e4m3 KV fork (not an engine feature): 3 write kernels, 8 read kernels, 16 KiB/token, quality at parity with llama.cpp's f8_e4m3. Four 196,608-token sessions admit on one R9700.

- [x] A1: e4m3 store/read transforms, fail-closed, 11 kernels
- [x] A2: Quality gate — teacher-forced KL 0.00304 nats, top-1 99.72%; decode-regime KL 0.0051
- [x] A3: Admission frontier — 4x196,532 at 27.54 GiB; prefill_capacity 4096 is the ceiling
- [x] A4: Prefix cache on (cache_target_bytes default) — repeat 184K turn 80-85 s -> 1.7 s
- [x] A5: Sampling rule — never drive at temperature 0; card settings from GGUF metadata

### Bundle B — Measurement infrastructure and gates (COMPLETED 2026-11-23)
- [x] B1: `tools/c2/measure_span.py` — provenance gate, deltas by construction, bytes from dtype
- [x] B2: Fail-closed replay validation (triple entry binding: launch == compile == profiled)
- [x] B3: Service gates — real drain, verified stop, validated completion, immutable restore state
- [x] B4: Resident-context eviction gate (`--allow-context-eviction`)
- [x] B5: `package_handoff.sh` — verifier + self-tests run from a clean extraction
- [x] B6: `test_gates.py` (10 controls), `test_service_gates.py` (29 controls), dequant selftest

### Bundle C — Kernel campaign v1 (COMPLETED 2026-11-24)
- [x] C1: L1 specialization — remove 3 inactive token groups (0.72x of generic-relative L1)
- [x] C2: U4 four-key within-page unroll — 1.34-1.40x over L1; disassembly confirms 8 loads before the first wait
- [x] C3: Split-count sweep 32/64/96/128/256/512 — 256 is the joint optimum with combine
- [x] C4: A4 independent accumulators — LOSS (0.96x of L1); dependency chain was never binding
- [x] C5: Near/far traversal split — LOSS (+5.8 to +9.2%)
- [x] C6: LDS GQA sharing — LOSS (1.18-1.20x worse on production shape)
- [x] C7: Combined U4+C=256: 8.442 -> 3.892 ms per four-span dispatch at 196,608 (2.17x generic)

## Unresolved Issues
- The 2.17x figure is a per-dispatch kernel win on a fixture. No end-to-end four-session measurement exists.
- `combine` is priced in a microbenchmark (16 live rows) but never exercised on producer-written partials.
- One piece of the campaign IS in production: the C=256 split geometry (live `8adfbef1…`, +11.5% at 195K). The U4 body is not.

## Active Work Bundles

### Bundle D — which kernel production actually launches (IN PROGRESS 2026-11-24)
**Project directory:** `~/projects/inkling`
**Why it still matters:** it decides whether the entire campaign applies to production at all. The shipped program branches `scf.if %single` where `%single = (t == 1)`:
- `%single` true -> `g_ink_attn_split` (the kernel we did NOT optimise)
- `%single` false -> `g_ink_attn_split_span` (the kernel we did optimise)

Every slot repeats this, and SWA mirrors it (`g_ink_attn_split_swa` vs `_swa_span`). If the engine sets `%t` to the live token count, a single-session step never touches our kernel; if it sets capacity 16, `%single` is never true and it always does. Earlier source reading (`KERNEL-SPEC.md`, commit 8544bc3) said production launches `split_span`; this branch says otherwise for `t==1`. Unresolved.

- [x] D1: **Settled for the single-session case.** The C=256 deploy's 195K ladder rung is single-session and gained +11.5% from geometry alone, on a program whose only change is the split constant — and that rung runs `g_ink_attn_split`. So `%single` is taken at one session, and the campaign's span-kernel body work does not apply there
- [x] D2: **Settled.** A four-session step sets t=4, spans=4: not `%single`, so it takes split_span with one token per span - the shape U4 was qualified on. Confirmed by deploying it (below)
- [ ] D2-old: Settle the multi-session case: with 4 concurrent sessions, does a step set `t = 4` (span path, campaign applies) or pad to capacity 16 (also span path)? Measure by comparing a 4-session step's depth delta against `g_ink_attn_split_span` device time
- [ ] D3: Record both answers in `KERNEL-SPEC.md` and correct the earlier reading that said production always launches `split_span`

### Bundle E — v12 P0-2: the SWA half of the split-count change (COMPLETED 2026-11-24)
**Project directory:** `~/projects/inkling`
`make_splits.py` rewrites the split constant globally, so C=256 also raises the effective SWA splits from 64 to 128 across **40 of the 48 attention evaluations per token**. §26's arithmetic models only the 8 full-attention layers.

- [x] E1: Confirm from `make_splits.py` which kernels it rewrites (SWA split, SWA span, combine) and the effective split cap at a 1,024-token window — 5 kernels + scratch constant; SWA s_eff caps at min(s_need=128, C): C=64→64, C=256→C=512→128 (RESULTS §27.2)
- [x] E2: Paired measurement of `g_ink_attn_split_swa_span` + `g_ink_attn_combine(sliding=1)` at C=64 vs C=256 — SWA split 145.4→132.9 µs (−8.6%), cmb_swa 23.3→42.8 µs; net SWA-layer gain at C=256 is small but positive (RESULTS §27.3-27.4)
- [x] E3: If SWA regresses, build the shared-layout variant — NOT NEEDED: SWA does not regress at C=256 (−8.6% on the split; the combine cost-back is priced in §27.4)

### Bundle F — v12 P0-1: combine with realistic live rows (COMPLETED 2026-11-24)
**Project directory:** `~/projects/inkling`
`fixtures25.py:816` sets `info[:, 2] = 1` for all 16 rows, so the measured combine cost is 16 live tokens, not 4. The C=512 rejection ("combine cancels the split gain") rests on that fixture and is therefore unproven for production.

- [x] F1: Add `cmb_1live`, `cmb_4live`, `cmb_16live` cases (capacity 16 fixed, `info[:,2]` set for 1/4/16 rows) with references regenerated per case — `make_cmb_live.py` + `C25_CMB_LIVE` gate (gen byte-identical when unset); dead-row zero-store path verified against the production combine body
- [x] F2: Re-run the C=64/256/512 comparison on split+combine **total**, and re-decide whether 512 is worth it — at L=1/4 the 512 net flips from −7 µs (L=16) to a ~70 µs/layer win, but inside the split-side spread band, with halved headroom and a cache-miss-bound combine; **decision unchanged: ship 256** (RESULTS §27.5)

### Bundle G — Producer -> real combine composition (IN PROGRESS 2026-11-24)
**Project directory:** `~/projects/inkling`
- [ ] G1: One bench that runs the U4+C256 producer then the real combine on the producer's own partials, checking final quantised output and qsum against the f64 oracle
- [ ] G2: Exercise 4 paged rows, layer slots 0..7, boundary depths, zero/one/dead spans, and differing live-token layouts

### Bundle O — the t==1 kernel: ablate, then transform (NEXT 2026-11-24)
**Project directory:** `~/projects/inkling`
`g_ink_attn_split` is what a single-session decode step actually runs (see Bundle D). It is 194 lines with 8 f8E4M3 loads, 2 subgroup reduces and 3 loops, against the span kernel's 452 lines — it has never been optimised and never been ablated. Today's deploy moved it 11.5% with **geometry alone**, which means the geometry lever was the only one still available there.

**Constraints established today, which define what is worth trying:**
- **The split lever is exhausted at 256.** `g_ink_attn_split` already launches `workgroups(%tokens, 8, 256)`; 256→512 nets zero because combine eats the split gain. Do not propose "more workgroups" as a direction.
- **The split lever cannot apply to SWA at all.** `g_ink_attn_split_swa` reads zero f8E4M3 views (the ring is f16 at 2048 B/position) and its splits are capped by the 1,024-token window — C=512 raises them no further than C=256. That is 40 of the 48 evaluations per token.
- **Structural rebalancing is untested on this kernel.** Accumulators, LDS sharing and near/far all lost on the *span* kernel after its load pipeline was fixed. The honest reading is "fix latency hiding first, then re-test structure", not "structure is dead".

- [x] O0: **U4 body deployed and measured end-to-end**: 90.67 (C=64) -> 97.29 (C=256) -> 121.12 tok/s (U4+C=256) aggregate at 4 x 121,709 tokens, +24.5% over C=256, repeat pairs within 0.3%. Required the `%one_per_span = (t == spans)` guard; an unconditional retarget hung on short-prompt prefill, which shares the split_span branch. Guard-off control (same program, guards forced false) measures 96.97 tok/s, identical to base, which isolates the gain to the kernel body rather than the environment
- [ ] O4: Replace the `t == spans` proxy with the metadata-length guard the checklist demands, and add the mixed-batch test (0/1/2/16 lengths) proving a mixed launch does not select the fast kernel. The proxy is unsound if a span is empty
- [ ] O5: Repeat the C=64 rung (currently n=1) so all three rungs have two runs
- [ ] O1: Ablate `g_ink_attn_split` the way the span kernel was ablated — diagnostic variants removing the softmax chain, the dot/reduce, and the arena loads (labelled diagnostic, never promotable, per METHODOLOGY). Establish where its ~1.21 ms at one-deep 196,608 actually goes
- [ ] O2: Apply the U4-style load-pipeline transform only if the ablation says the load path dominates; if it does not, say so and stop rather than repeating the A4 mistake
- [ ] O3: Re-test one structural idea on this kernel once latency hiding is fixed (LDS sharing is the natural one, since the GQA-wave duplication is the same)

### Bundle N — C=256 is deployed and measured end-to-end (DONE 2026-11-24)
**Project directory:** `~/projects/inkling`
First campaign change to meet the serving binary. Geometry only (no body change), so it needs no
dispatcher guard and applies to whichever kernel the runtime selects, including all 40 SWA layers.
Superseded by O0, which adds the U4 body behind a guard.

- [x] N1: Built from the pinned base with `make_splits.py`; kernel.def set identical to the base
- [x] N2: Deployed fail-closed (drain -> idle gate -> stop -> backup -> swap -> active + 200 + real completion). Rollback exercised twice during bring-up and works
- [x] N3: Paired ladder, same day: 69.2->71.2 shallow, 64.1->62.0 at 4K, 58.4->57.9 at 18K, **29.4->32.8 at 195,424 (+11.5%)**
- [x] N4: Live program `8adfbef1…`; C=64 original preserved at `program/llm.loom.bak-c256` (`d30ae3eb…`)

**What it establishes:** the +11.5% at the operating point is the *plain* `g_ink_attn_split` kernel (t==1 takes the `%single` branch), i.e. pure geometry on the un-optimised body. The campaign's body work is not in it. It also confirms the P0-3 branch exists as the review described.

## Remaining Tasks (for future runs)

- Bundle H: end-to-end four-session canary on the serving binary (needs the dispatcher work first)
- Bundle I: layer slots 1-4 and 6-7 in the qualification matrix (only 0 and 5 proven)
- Bundle J: prefix-cache fork/eviction page-map patterns
- Bundle K: doc-8 kernel shortlist items B1 (17 `_rdna4` twins: dispatched? better ISA? time share?), B2 (gfx1201 dispatch-size anomaly at 2048/4096/6144), B3 (KV store baseline at 2 and 4 sessions)
- Bundle L: re-sweep splits 192/320/384 now that E and F are closed — the mid-rung 0.8-3.3% loss at C=256 is the only regression left to work off, and nothing else remains in the split axis
- Bundle M: U8 eight-key unroll (16 loads in flight; ~24 VGPR) — exploratory, after integration

## Session Log

| Date (Local) | Task | Status | Notes |
|---|---|---|---|
| 2026-11-22 | A1-A5 fp8 KV | DONE | 4x192K on one R9700, KL at parity with llama.cpp |
| 2026-11-23 | B1-B6 measurement infra | DONE | 9 external reviews; each found real gate defects, all closed |
| 2026-11-23 | Throughput baseline | DONE | 67.9 tok/s shallow, 29.0 at 180K; no regression from kernel work |
| 2026-11-24 | C1-C7 kernel campaign | DONE | 2.17x per four-span dispatch; 3 of 6 ranked ideas won |
| 2026-11-24 | v12 review triage | DONE | 3 P0s verified from source; D opened as the highest-value question |
| 2026-11-24 | doc 8/9 (lean-kernel) | DONE | Erratum: KV is 1 byte/position (fp8), not 2; Loom Reader accepted with 4 non-blocking findings |
| 2026-11-24 | v12 E/F + deploy | DONE | 48-layer breakdown measured; C=256 deployed and +11.5% at 195K end-to-end |
| 2026-11-24 | /tmp durability | DONE | pinned programs moved to ~/c2/programs; 0 /tmp refs left in tools/ |
| 2026-11-24 | Bundles E+F, C=256 deploy | DONE | 48-layer sum 71.2→65.5 ms/step (−8.0%); 512 rejection was fixture-bound (still not shipped); geometry-only C=256 deployed: 195K rung 29.4→32.8 tok/s (+11.5%, 34.0→30.5 ms/step) in same-day paired A/B, RESULTS §27 |

## Session Summary

Bundles A-C are complete: fp8 KV in production on four 192K sessions, a measurement harness that now
fails closed on nine classes of defect, and a kernel campaign that took the four-span full-attention
dispatch from 8.442 ms to 3.892 ms (2.17x) with independent source reconstruction confirmed by review.

The v12 review raised three P0s; all three were verified against the shipped program rather than taken
on faith. Two are fixture mismatches (combine uses 16 live rows; the split change also moves 40 SWA
layers). The third is more serious and is the next session's work: the program branches on `t == 1`
between the plain split kernel and the span kernel we optimised, so whether the campaign applies to
production is not yet settled. Bundles E and F are now closed with real measurements, and the first campaign change is **deployed and
measured end-to-end**: with the U4 body deployed behind the span-length guard, four-session aggregate
decode at 121,709 tokens went 90.67 (C=64 base) → 97.29 (C=256 base) → 121.12 tok/s (U4+C=256), and the
geometry-only single-stream ladder showed +11.5% at the 195K operating point against 0.8-3.3% losses at
mid depths. Guard-off control (same program, guards forced false) gives 96.97 tok/s, which attributes
the gain to the body rather than the environment.

**Work direction, revised today.** The campaign proved that memory-level parallelism is the lever: a deeper
per-workgroup load pipeline (U4, 1.34x) and more workgroups (splits to 256, 1.15x) both won, and both are
exhausted — 512 nets zero, and SWA cannot be subdivided at all. What is left is the kernel those levers were
never applied to: `g_ink_attn_split`, the `t == 1` path a single session actually runs, which already has 256
splits and has never had its body touched. So the trajectory is **ablate it, then transform it** (Bundle O),
not "make everything smaller" — and structural changes get re-tested only after latency hiding is fixed.

Durability: the two byte-pinned base programs existed only in `/tmp/fp8step24` on [gpu-host] with five scripts
pointing there. They now live in `~/c2/programs` with matching shas and every reference in the repo was
repointed; `L1_U2.loom`, which also existed only in /tmp, regenerates to its recorded hash. Bundle D
remains the open strategic question, and Bundle O (the t==1 kernel) is the newly visible lever.

Bundles E and F are now closed (RESULTS §27). The 48-layer attention accounting at 184K depth and
production live-row counts: the 4-session decode step costs 71.2 ms of attention device time at C=64
and 65.5 ms at C=256 (−8.0% lower bound; single-session 34.5 ms wall step is a different shape — one
deep full-attn span is 2.45 ms, so 8 layers ≈ 19.6 ms fits inside it). C=256's SWA half is a small net
gain (s_eff caps at 128 in the 1024 window), and the C=512 rejection was fixture-bound: at 1/4 live
rows its net flips to a ~70 µs/layer win, but inside the measurement band with halved headroom — 256
ships. The geometry-only C=256 program (make_splits output, no body changes, 5 kernels + scratch
constant re-parameterized) is deployed to the serving binary with fail-closed rollback, and the
same-day paired ladder confirms the win at the operating point: 29.4 → 32.8 tok/s at 195,424 tokens
(34.0 → 30.5 ms/step, +11.5%, far outside the ~2% day-over-day drift band), with 0.8–3.3% at the
mid/deep rungs where the 256-split fixed cost outruns the re-partitioning gain. The v12 P0-3
branch is confirmed in production: `scf.if %single` dispatches the plain `g_ink_attn_split[_swa]`
kernel at t==1 and the campaign-optimized span kernel at t>1 — both were re-parameterized to
C=256, and the +11.5% single-session (t==1) very_deep rung proves the plain path benefits too.
What P0-3 leaves open: the plain kernel has not received the campaign's 2.17x body optimisation
(span-only), so the t==1 path is the slower of the two. Next: bundle L (re-sweep 192/320/384)
to test whether the mid-rung loss can be bought back.

## Research intake — 2026-11-27 (papers + new-maths)

Materials read and assessed today. Full notes: `docs/29-LOOPED-MODEL-RESEARCH.md` (papers) and
`[project-home]/projects/lean-kernel/docs/31-NEW-MATHS-ACTIONS.md` (mathematics wave).

### Papers

| paper | what it is | verdict for us |
|---|---|---|
| **Floodgates** (arXiv 2611.33896) | LoRA adapter drafts a block of mask tokens from a shallow loop, conditioned on the deep prefix cache from verification; up to 7.5x on looped models | **Not actionable as a serving lever.** Inkling-2-Mini *is* looped (24 layers, middle 12 run 3x = 48 visits, weight reuse literal in the IR), so the architecture fits — but our own MTP measurements (acceptance 0.53/0.83, +5% at depth 1, +3.6% at depth 2, regression at depth 4, because verifying N tokens costs ~N passes as the MoE expert union grows) put its ceiling at **0.93x, a slowdown** even at their best acceptance. Revisit only if the verify cost changes. |
| **PackLoop** (arXiv 2611.30205) | Row-packed self-speculative decoding under concurrency, 1.25x median over existing schedules, gain grows with concurrency and context | Needs SDK scheduler control we do not have and a multi-position kernel (our span 16 costs 8x span 1). The one cheap test is a **span sweep 2/4/8 at 196K**: kill if marginal position cost >= 1.2x linear. |
| **MoLT** (arXiv 2611.34923) | KV-as-memory between loops, single-traversal decoding, needs 100B tokens of continued pretraining | Non-starter on one card (~1.5-2 years of our nightly lane). Architecture research only. |

Note also: the visit count is **48**, not the "44" that appears in several older notes.

### Mathematics wave

Adopt: the **Comparator challenge-file discipline with a sabotage acceptance gate** (closes the "spec and proof by the
same process, proving something weaker" failure mode), **nanoda** as an independent kernel in the CPU gate, a
**toolchain hash pin**, and the crossover-table paragraph. Ignore the complexity results with the reasons recorded —
9/4 exponent, FFT exponent, integer multiplication, LP, VP!=VNP are all outside our working sizes. Stable rank is not
a KV4 pre-screen; the honest cheap substitute is an offline 4-bit reconstruction error on captured KV arenas.

- [x] **norm/conv per-launch timing (sweep S-12)** — attempted 2026-12-01, closed NOT MEASURABLE:
      the profiler truncates at 32 captured rows per profile (32 of 129, with
      `dispatch_distribution_heterogeneous` and `unstable_dispatch_p90_to_p50`), so any case with more
      launches than that gives a partial window. Evidence and the six-run post-mortem in
      `tools/c2/normconv-timing-20261130/RESULTS.md`. Two routes if it is wanted later: emit one-launch
      module cases and take p50 over replays (cheap, ours, `build_normconv.py` change), or ask upstream
      for a configurable capture window (SDK).
- [ ] **Span guard cannot be fixed in the command stream.** The `%t == %spans` proxy is refuted and
      still deployed at 16 sites; the corrected guard needs a `view.load` inside the command schedule,
      which the runtime does not represent (two formulations measured, both 503: v1 never registers, v2
      registers then fails the first request; production command bodies contain zero `view.load`).
      Kernel-level routing and output equivalence are proved on silicon (`spangard-20261130`: R1/R2/R3
      pass, R2 bitwise). Open decision: always take the general body (cost = the fast path's win, not
      yet measured in that comparison), or request command-schedule metadata reads upstream.
