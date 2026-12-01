# CORRECTION (orchestrator, 2026-11-26): this window is VOID, not a +3.3% win

The numbers below are real, the statistic reported in them is not the pre-registered one. Computed per the rule
(per-round `rho_X = S_A / S_X`, `S = 4000 / R`), from the same run files:

| arm | r1 | r2 | r3 | mean rho | rounds > 1 |
|---|---:|---:|---:|---:|---:|
| B (bundle) | 1.0178 | 0.9360 | 0.9534 | **0.9691** | 1 of 3 |
| C (bundle − combine) | 1.0421 | 0.9669 | 0.9274 | **0.9788** | 1 of 3 |
| D (t1 only) | 1.0571 | 0.9545 | 0.9985 | 1.0034 | 1 of 3 |

Null gates: `|rho(An1,An2) − 1| = 0.0251` against a 0.005 gate; `|rho(A1,A3) − 1| = 0.0606` against 0.010. **Both
fail.** Under the pre-registered rule a failed null gate voids the window; it is not neutral, and the ship clause
(`mean rho_B >= 1.010`, `n_B = 3`) is not met either.

The "+3.3% mean / +3.7% median" figure in the tables below is a ratio of per-arm means taken across a session whose
A arm itself moved 102.88 → 98.08 → 97.00 tok/s. That is an unpaired comparison over a 6% drift; it is not
evidence for or against the bundle. Recorded: `results/decision_per_rule.json`.

What this window did establish, and it is worth having: the bundle is numerically inert (KL 0.0 over 184,000
tokens), every run was clean (zero page faults, pinned clocks, all `cached_tokens` zero, 21/21 service transitions
verified), the t1-only arm is neutral, and two fail-open defects in `serve-variant.sh` were caught by the new
safety tooling before a deploy could silently do nothing.

What it invalidates: the assumption that within-session repeated A runs agree to 0.5%. Measured here, they agree to
2.5% (tight pair) and drift 6% (A1 vs A3). The next window is redesigned around that: 16 adjacent pairs, decode-only
timing, and a pre-registered sigma the design can actually beat.

---

# End-to-end batch window — bundle vs deployed, production-shaped serving (2026-11-26)

**Question.** Does the five-change bundle beat the deployed program in production-shaped
serving (throughput + stability), and does everything still work after the 2026-11-27 tooling
changes (first real use of the safety tooling)?

**Not re-litigated.** The bundle is logit-bit-identical to the deployed program (KL 0.0 over
184,000 hard-text tokens, `tools/c2/ablation/bundle/kl-arm-2026-11-26/`). This window measures
throughput and stability only.

**Window.** 2026-11-26T02:30:05Z → 03:32:45Z, **62 min 40 s** (plan 70–90, hard cap 150).
20 runs (14 W1 + 6 W2), 21 service transitions, zero failures, production restored and
re-verified at the end.

## Arms (hash-pinned)

| arm | what | program sha256 |
|---|---|---|
| **A** | deployed | `3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2` |
| **B** | bundle (5 changes) | `8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478` |
| **C** | bundle without combine | `99eda7af900e7ce0d9dd0d1dce5db2d908e104338de824692ab1f11ecfb6bbae` |
| **D** | t1-only SWA z-extent (change 1's unmeasured half) | `5d61eb3af2bc07dedd1d26902c5cd5c89be4e0a91d9c3e47c260f3697244645b` |

B/C/D regenerated with `./tools/c2/reproduce_program.sh tmp/reproduce bundle` (byte-identical to
the pinned manifest), hash-verified at generation, at transfer to [gpu-host], and at scratch-package
build. A is the deployed file itself (no copy). Scratch packages on [gpu-host] are
`cp -al` hardlinks of `[deploy-root]/Inkling-2-Mini-fp8kv` with only `program/llm.loom` swapped;
deploy docs differ from production (`dbf2947d770fd5cf…`) only in `model.path`
(B `87d29834…`, C `2b5193c0…`, D `b08de30a…`).

## Setup (safety tooling, first real use)

- **Backup first (trap 17).** `serve-variant.sh backup` saved the production drop-in
  (`1b75de71385319498b49dd5ef651b10fdb7e5df1283b11309adbcb321fdb4214`,
  `[user-home]/c2/serve-variant-backup/`) before anything touched the unit. `restore` without a
  saved drop-in refuses (selftest-verified before the window); every in-window restore verified
  the backup sha before installing.
- **Two fail-open defects found and fixed in `serve-variant.sh` before the window** (commit
  `0119c2e`; selftest extended 6 → 11 cases, PASS locally and on [gpu-host]):
  1. *Wrong drop-in dir.* The default was the short form `loom-serve-gfx12.d`, but systemd loads
     drop-ins for `loom-serve-gfx12.service` from `loom-serve-gfx12.service.d`. A deploy would
     have written an inert drop-in, the restart would have kept running the previous arm, and the
     post-deploy sha verify (which resolves the program from the just-written drop-in) would have
     passed trivially — a silent no-deploy. Fix: auto-resolve (exactly one of the two namings
     existing wins; both → `AMBIGUOUS_DROPIN_DIR`; neither → create the `.service.d` form).
  2. *Hardcoded 2-flag ExecStart.* The deploy template dropped `--device/--pool_backing/
     --memory_bytes` — on the three-GPU host that un-pins the device. Fix: the arm ExecStart is
     **derived** from the currently-effective command (current drop-in, else the unit file,
     continuation lines joined) and only the exactly-one `--model=` is swapped; `--doc` is now
     required (`NO_DEPLOY_DOC`), `--port` re-targets the exactly-one `--listen=`
     (`BAD_BASE_EXECSTART` / `NO_BASE_EXECSTART`).
- **Ladder provenance (trap 18).** Every run recorded `--arm-program` (the program that served it)
  and the deploy-doc sha; the W2 card also records `arm_equals_deployed` (true for A, false for
  B/C/D by design — `[deploy-root]` keeps the deployed program). `cached_tokens` non-zero is refused;
  all 56 W1 sessions and all W2 runs measured `cached_tokens = 0`.
- **Temperature 1.0** (ladder default; 0 refused). Every number in this window is t = 1.
  **None is comparable to any pre-2026-11-27 number, including the published 121.12 tok/s** —
  those are greedy. Within-window A-vs-B only.
- **Fixture stamps (trap 19).** `backfill_fixture_stamps.sh` ran on [gpu-host] first: **11 dirs
  stamped `UNKNOWN`** (with reasons): `fixtures-p3-fp8{,-s32,-s96,-s128,-s256,-s512}`,
  `fixtures-smoke`, `sconvt16/fixtures`, `breakdown256/fixtures`, `swaz128`, `c25/fixtures`.
  **0 dirs got a real hash** — the two dirs with evidence-backed pairings
  (`[user-home]/c2/fixtures` → f16 `10d92c99…`, `[user-home]/c2/scratch/fixtures25` →
  fp8 `d30ae3eb…`) do not exist on [gpu-host]; the pairing-evidence programs themselves exist and
  hash-verify. Re-run is idempotent (mtimes unchanged).
- **Tool hashes** (local == [gpu-host]): `serve-variant.sh fbd86084…`, `c4_ladder.py af3cfadb…`,
  `throughput_ladder.py 049064e2…`, `fixture_program.py 5cab213c…`,
  `backfill_fixture_stamps.sh fc6f27a6…`.
- **Driver.** `run_batch_window.sh` (this dir): every transition through `serve-variant.sh`
  (drop-in swap + restart + running-program-sha verify + completion + capacity verify); arm A runs
  on the production service with each A slot preceded by a full restart so all A runs start from a
  fresh, empty-pool service; fail-closed — any refusal or outage restores production first
  (the trap never fired).

## W1 — c4 ladder (4 concurrent sessions × ~124k prompt tokens, 64 decode tokens)

Depth target was 184,000 by the chars/4 heuristic; the tokenizer compresses the repetitive filler
to 124,431–124,436 prompt tokens. Identical prompts per arm, so the comparison is unaffected.
Order: A1 B1 C1 D1 · An1 An2 · B2 C2 D2 A2 · C3 D3 A3 B3.

| run | arm | salt | depth | agg tok/s | tok/s s0–s3 | ttft s | decode s |
|---|---|---|---:|---:|---|---|---|
| A1 | A | `dc01c371c3a7` | 124434 | **102.88** | 24.29 24.29 27.15 27.15 | 102.57 102.57 201.31 201.31 | 2.59 2.59 2.32 2.32 |
| An1 | A | `3c685a8df7dc` | 124435 | **97.80** | 23.02 25.88 25.88 23.02 | 96.56 195.43 195.43 96.55 | 2.74 2.43 2.43 2.74 |
| An2 | A | `ce71d3eb7726` | 124434 | **100.32** | 23.60 23.60 26.56 26.56 | 102.54 102.54 201.35 201.34 | 2.67 2.67 2.37 2.37 |
| A2 | A | `1dea293d13f2` | 124433 | **98.08** | 25.70 23.34 23.34 25.70 | 195.53 96.62 96.62 195.52 | 2.45 2.70 2.70 2.45 |
| A3 | A | `1a8a93dd00e3` | 124436 | **97.00** | 22.65 22.65 25.85 25.85 | 96.59 96.59 195.56 195.56 | 2.78 2.78 2.44 2.44 |
| B1 | B | `7ad01641d0b7` | 124435 | **101.08** | 24.13 24.13 26.41 26.41 | 96.55 96.55 195.36 195.36 | 2.61 2.61 2.39 2.39 |
| B2 | B | `bcc05269141d` | 124434 | **104.79** | 24.45 24.45 27.95 27.94 | 96.47 96.47 195.12 195.12 | 2.58 2.58 2.25 2.25 |
| B3 | B | `1bf91360b7ac` | 124436 | **101.74** | 24.03 24.03 26.84 26.84 | 96.46 96.46 195.24 195.24 | 2.62 2.62 2.35 2.35 |
| C1 | C | `d830925c9429` | 124431 | **98.72** | 23.14 23.14 26.22 26.22 | 96.55 96.55 195.45 195.44 | 2.72 2.72 2.40 2.40 |
| C2 | C | `261b0d375429` | 124434 | **101.44** | 24.21 24.21 26.51 26.51 | 96.45 96.45 195.17 195.17 | 2.60 2.60 2.38 2.38 |
| C3 | C | `3753591a90af` | 124433 | **104.59** | 24.72 24.72 27.58 27.57 | 96.55 96.55 195.27 195.27 | 2.55 2.55 2.29 2.29 |
| D1 | D | `5a1e090cbb89` | 124435 | **97.32** | 25.70 22.96 22.96 25.70 | 195.49 96.57 96.57 195.48 | 2.45 2.74 2.74 2.45 |
| D2 | D | `14a600a4808c` | 124434 | **102.75** | 27.05 24.33 27.05 24.32 | 195.22 96.50 195.22 96.50 | 2.33 2.59 2.33 2.59 |
| D3 | D | `c1f738483cff` | 124432 | **97.15** | 22.88 22.88 25.70 25.69 | 96.49 96.49 195.35 195.34 | 2.75 2.75 2.45 2.45 |

Per-arm aggregate tok/s:

| arm | n | mean | median | stdev | range |
|---|---:|---:|---:|---:|---|
| A | 5 | 99.22 | 98.08 | 2.39 | 97.00–102.88 |
| B | 3 | 102.54 | 101.74 | 1.98 | 101.08–104.79 |
| C | 3 | 101.58 | 101.44 | 2.94 | 98.72–104.59 |
| D | 3 | 99.07 | 97.32 | 3.19 | 97.15–102.75 |

- **B vs A: +3.32 tok/s mean (+3.3%), +3.66 median.** B's worst run (101.08) is above A's mean
  (99.22); A's best (102.88) is inside B's range. The gap is the same order as A's within-window
  spread (stdev 2.39 ≈ 2.4%) — directionally consistent, not tight at n = 3 per arm.
- **C vs A: +2.36 mean (+2.4%).** The four non-combine changes account for most of the gain.
- **B vs C: +0.96 mean (+0.95%).** The combine change's marginal in the composite — its
  per-launch card says NEUTRAL (1.1993×, below the 1.30 gate); consistent within noise.
- **D vs A: −0.15 mean (−0.2%), ranges fully overlapping.** The unmeasured t1-only half costs
  nothing in production-shaped serving.
- ttft pattern (two prefill waves, ~96 s then ~195–201 s) is identical across arms — the
  scheduler takes the four long prefills in pairs. A1/An2 (the two runs straight after a plain
  restart, pool unallocated at t−0) show the same shape: no measurable first-run load penalty.
- Generated output is sane in every run: at 124k depth the model spends the 64 decode tokens in
  `reasoning_content` (thinking before the answer); rate measurement is unaffected.

## W2 — throughput ladder (single session, t = 1, --repeats 1)

Order A D A D A D — the ladder runs at t = 1, exactly where change 1's unmeasured t1-only
half acts; A vs D **isolates** that half (B and C contain it too, mixed with the other changes).

| rung | A (n=3) | D (n=3) | D − A |
|---|---|---|---|
| shallow (200 chars) | 68.95 71.61 71.01 (mean 70.52) | 71.50 69.20 71.14 (70.61) | +0.13% |
| mid (16 000) | 60.19 62.37 61.92 (61.49) | 62.30 60.37 62.04 (61.57) | +0.13% |
| deep (70 000) | 56.33 58.32 57.86 (57.50) | 58.21 56.40 57.98 (57.53) | +0.05% |
| very_deep (720 000) | 32.23 32.84 32.70 (32.59) | 32.85 32.31 32.76 (32.64) | +0.15% |

D is within 0.2% of A at every rung, interleaved — the t1-only change is throughput-neutral
across the whole ladder, as W1 already indicated. W2 also exercised the new provenance recording
under scratch-package deploys (`arm_equals_deployed=false` for D, with the arm sha recorded).

## Stability

- **Zero GPU page faults** across the window (baseline 50 cumulative at 02:30:00Z; per-run
  before/after delta = 0 in all 14 W1 runs; W2 cards record `gpu_faults_this_boot=0`).
- **No throttling**: mclk pinned at 1258 MHz (level 5) before and after every run; junction
  40 °C at rest → 63–64 °C under load.
- **VRAM**: 18.2 GB (weights + elastic pool, post-verify) → 25.6–26.0 GB under the 4×124k load,
  released on drain/restart.
- **Service identity**: `ExecMainPID` unchanged within every run; 21/21 transitions verified
  (running-program sha + completion + capacity 196608): 12 deploys (B×3, C×3, D×6), 7 restores,
  2 production restarts.
- All 56 W1 sessions completed 64/64 tokens; `cached_tokens = 0` everywhere (no prefix-cache
  contamination — every prompt is salted).

## Restoration and final state

Final restore 03:32:45Z. Re-verified at 03:35:41Z: unit active (pid 3148921); drop-in sha ==
backup sha (`1b75de71…`); deployed program `3037bff8…`; completion healthy
(`content: "ok"`, `finish_reason: stop`, `cached_tokens: 0`); context capacity 196608; no stray
processes (the second `loom-serve` on [gpu-host] is the pre-existing qwen35 model on a different
GPU, untouched). Scratch packages, arm programs, deploy docs and all results remain on [gpu-host] at
`[user-home]/c2/batch-20261126/` for audit; no production state changed.

## Verdict

1. **Throughput.** All three B runs exceed A's 5-run mean (99.22), and B sits +3.3 % / +3.7 %
   (mean/median) above it; C shows the gain comes from the four
   non-combine changes, combine is marginal (+0.95 %, per-launch NEUTRAL), D (the previously
   unmeasured t1 half) is neutral. Honest caveat: n = 3 per arm and A's own within-window stdev
   is 2.4 %, and A's best run (102.88) is inside B's range — so the size of the gain is
   "≈3 %, consistent direction", not "3.00 ± 0.1 %".
2. **Stability.** No page faults, no throttling, no dropped sessions, all transitions verified —
   everything works after the tooling changes, and the tooling itself caught two fail-open
   defects (silent no-deploy, device un-pinning) before they could bite in production.
3. **Deployment gate.** This window is the throughput/stability evidence; the gate decision is a
   separate, pre-registered one (threshold convention and gate live in
   `docs/15-KERNEL-QUEUE.md`). Nothing here moves it on its own.

## Reproduce

```
# arms (byte-identical to the pinned manifest)
./tools/c2/reproduce_program.sh tmp/reproduce bundle
# window analysis over the saved results (this dir, results/)
python3 tools/c2/batch-20261126/analyze_batch_window.py tools/c2/batch-20261126/results
```

Per-run artifacts: `runs/<label>.json` (ladder summary), `runs/<label>.context.json` (arm sha,
deploy-doc sha, prompt shas, salt, GPU before/after, fault delta, pid), `runs/<label>.stdout`;
W2: `ledger/w2[ad][123].jsonl` (+ `.stdout`); `preflight.log` (baseline), `driver.log`
(full transition log).
