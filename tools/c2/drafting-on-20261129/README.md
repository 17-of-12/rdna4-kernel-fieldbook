# drafting-on: enable speculative decoding on the fp8 package — pre-registered config-only decision window

Window 2026-11-29. Card: [gpu-host] (192.168.4.15), R9700 (GPU-df296ae94fa9916a,
0000:64:00.0, card3 — the only card this window touches). **Status:
PRE-REGISTERED — no card contact yet.** Every limit, rule and stop condition
below was written BEFORE any card invocation and is the single source of truth
(`rules.json` is the machine-readable form; drivers must not deviate).

## What this window decides

Whether to flip `draft_depth` from 0 to a non-zero value on the fp8 production
deployment (`deploy-fp8-4x192k-big.json`, 4 sessions x 196,608 context,
card3). The decision is **config-only**: no program, prepare, storage or
control file changes. The drafter-fp8 window
(`tools/c2/drafter-fp8-20261129/README.md`) STOPped on the premise that the
drafter aliases the target pool; its same-day **CORRECTION** section retracted
that premise — the drafter's stages are bound by `control.loom` to a second,
disjoint draft region (`storage.loom` allocation 9: 2 planes x 2,048
B/position f16, own page-table copy) — so enabling drafting needs no kernel
change and is a config decision. The corrected static check now exists
(`bin/drafter_preflight.py`, binding-aware; it PASSES the fp8 package with
`draft_depth 2` and refuses mis-bound drafter / undetermined binding). What
remains — and what this window exists to answer — is the runtime and quality
question the static check cannot see: does the live service materialise the
draft region where `storage.loom` declares it, does the target's compute stay
bit-identical with drafting on, and is the measured throughput gain at the
operating shape worth it?

## Arms

| arm | `definition.draft_depth` | what |
|---|---:|---|
| A | 0 | baseline — the current production config (the drop-in's byte-identical behaviour) |
| B | 1 | drafting depth 1 |
| C | 2 | drafting depth 2 |

Fixed for every arm: `definition.continuation_epochs: 1`,
`cache_target_bytes=0`, all other `definition` fields byte-identical to
production. `draft_depth 4` is **excluded by pre-registration** (measured
regression, below). `continuation_epochs > 1` is **out of scope by
pre-registration** (silent server crash, below).

## Expectations — cited as the expectation, NOT the result

From `kernel-autotune/FP8-RESULTS.md` §2 (lines 622–646), measured at four
rows, `continuation_epochs=1`, at shallow depth and at 60K, in a prior
session, on this package's predecessor config:

- acceptance **0.53** (depth 1) / **0.83** (depth 2); tokens per verify 1.53 / 1.83
- decode gain **+5 %** (depth 1: 32.2 shallow / 38.6 at 60K vs 30.6 / 36.6)
  and **+3.6 %** (depth 2: 31.7 / 39.5)
- **depth 4 regresses** (29.4 / 31.1 tok/s) because verifying N tokens costs
  close to N single-token passes in this engine (the MoE expert union grows
  with every verified token — no amortisation of the weight stream)
- **`continuation_epochs=2` crashes the server with no log line past 60K
  depth** (the deployed process dies mid-request; lines 624–625) — the C9-era
  landmine, confirmed at 4 rows

None of that was measured at the operating shape (4x124k actual) and none of
it is a prediction: the decision rule below is keyed on this window's own
same-session measurements.

## Gates (fail-fast order; any failure → STOP, restore production, record REJECTED)

**G0 — static preflight (CPU, before any card contact; every arm doc).**
`python3 bin/drafter_preflight.py --storage [deploy-root]/Inkling-2-Mini-fp8kv/program/storage.loom
--control [deploy-root]/Inkling-2-Mini-fp8kv/program/control.loom
--program [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom --config <arm doc>`
must PASS for the arm doc, printing the region-vs-binding agreement (draft
region 2,048 B/position on warm/propose, target 1,024 on advance/verify).
`bin/serve-variant.sh` re-runs it on the card before every systemd step of
every deploy/restore. (The old preflight refused this package for a reason
its CORRECTION showed was wrong; the new one checks region-vs-binding
agreement and fails closed on undetermined binding.)

**G1 — materialisation delta (card, per arm, at registration).**
The runtime counterweight to G0: G0 proves the static contract, G1 proves the
service materialised it. Before/after each arm registration, `/v1/status`
(read-only) is probed:
- model id `inkling-fp8-4x192k`, `registration` `"ready"`, `status.phase`
  `"idle"`, `admission` `"open"`, `incarnation` exactly +1 vs the previous
  arm (a stuck incarnation = registration failure, not a slow start);
- pool memory: the committed-bytes delta vs the production baseline (same
  probe, idle) must equal the draft region's declared charge —
  **2 planes x 2,048 B/position x the pool's position count plus the
  page-table copy** — computed at window start from the pinned `storage.loom`
  (declared pool = 4 x 196,608 positions → ~3.0 GiB static, or the elastic
  per-depth form 4,096 B/position if the runtime pages it in — the rule is on
  the measured number, not the mechanism), and **no other delta** (the target
  region's charge must be unchanged by a config-only change);
- 4/4 sessions admitted at the operating shape (a 3/4 admission is a run
  failure — the production doc's own four-session budget note records that
  pushing the pool near its limit "makes the fourth session a coin flip
  (measured 3/4 twice, then a terminal registration failure)");
- `/metrics`: `draft_accepted_inputs` / `completed_epochs` present and
  incrementing on B/C, flat on A.

**Budget rule (pre-registered consequence of the arithmetic).** The production
drop-in caps the pool at `--memory_bytes=28gib` and the doc's budget note
records committed ≈ 25.57 GiB after a 4x124k round — leaving 2.43 GiB, less
than the draft region's ~3.0 GiB static charge. If, and only if, G1's
measured delta shows the arm does not fit under 28 GiB at 4x124k, that arm is
re-deployed at **`--memory_bytes=30gib`** (card3 is physically 32 GiB and is
exclusively this service's; the vLLM model runs on GPU0, a different card).
The 30 GiB value is the maximum the budget rule allows — never more — it
applies to the ARM drop-in only, and it is produced by a pinned, explicit
flag-swap (`--memory_bytes=28gib` → `30gib`, asserted exactly-once against the
base command in the driver) because `serve-variant.sh`'s contract swaps only
`--model=`. The production drop-in is never edited; restore always returns the
byte-identical saved production drop-in (28gib). If the 30 GiB arm also fails
G1 (admission or delta), the window is REJECTED as budgeted — not widened.

**G2 — quality, mechanistic: target compute invariance (the pool-region
audit, in its executable form).** The earlier work's quality gap:
`FP8-RESULTS.md:12` records the KL promotion gate could not run because the
server exposes no logprobs, so the draft path was validated
"rehearsal-grade" only. Classical per-token KL of *drafter vs target* is both
unrunnable (the drafter's own distribution is not observable through the API)
and, under the corrected binding model, the wrong gate: the drafter's
approximation quality affects **efficiency** (acceptance, G4) — it cannot
change the **target's** output unless the two regions interact. The only
quality-relevant failure mode of a config-only change is therefore: the
runtime materialises the draft region onto the wrong allocation and the
drafter writes corrupt the target's KV (G0 cannot see runtime
materialisation). G2 detects exactly that, and it is feasible with the
existing pinned instrument: the L2 logit-capture machinery
(`bin/kl-arm.py` patch + `tools/kl-depth2.py` capture — the same build and
corpus the headp40 window proved: deterministic pipeline, A-vs-A floor
**exactly 0.0** over 184,000 tokens) runs the pinned 184k hard-text sequence
(`/tmp/kl-entropy.txt`, single-session sequence service) on arms A', A'' (the
floor, fresh this window), B', C' — and **A' vs B' and A' vs C' must be
bit-identical: `kl_mean == 0.0` exactly** (the floor A' vs A'' must also be
0.0 or the instrument/restore is contaminated and no arm may be judged).
Why this IS the pool-region byte audit the dispatch names: the pipeline is
deterministic, so identical target state ⇒ identical logits; the sequence is
184,000 tokens under full attention, so **every target-pool slot written
during the run is subsequently read** — any drafter write that lands in the
target region (aliased draft table, wrong allocation slot, stride slip at
materialisation time) changes some later position's logits. A positive KL is
the aliasing hazard materialised (or a verify bug) — REJECT, STOP,
investigation. A direct pool byte-dump would be stronger but no such
instrument exists on the card (verified 2026-11-29: no pool-dump tooling in
the c2 shared or window trees); building one is SDK-patch work out of scope
for this window, and logit-identity over a sequence that reads every slot
closes the gap for the target region.

**G3 — quality, end-to-end: reference-answered holdout (multi-session
coverage).** G2 is single-session on one fixed text; the operating shape is
4 concurrent sessions. The draft region is pool-wide — a cross-session
draft-slot collision would not show in a single-session capture. G3 runs the
pinned 32-problem holdout (`holdout.json`, sha below; 16 arithmetic + 16
logic, exact short answers) at the operating shape: 4 sessions, 8 problems
each, `temperature 0`, fixed seed per request, greedy. Runs: A1, A2 (the
floor), then B, then C. Scoring: exact match after trim/casefold, numeric
answers compared numerically. Rules:
- A1 ≡ A2 on all 32 (the engine is deterministic; a spread means the floor is
  contaminated — no arm may be judged, same standard as G2);
- arm X passes iff X's score ≥ 30/32 AND X's score ≥ A1's score − 2 (one
  problem of tie/edge tolerance on a 32-problem set; a corruption of the kind
  G2 screens for would drop many problems, not one);
- if A1 itself scores < 30/32 the set is miscalibrated — STOP and recalibrate
  the set before any arm is judged (the set is pinned precisely so this is
  visible, not improvvised).
Justification for running BOTH G2 and G3 rather than either alone: G2 alone
cannot see multi-session draft-region interaction or shape-dependent behaviour
the fixed single-session text does not exercise; G3 alone cannot distinguish
a small quality regression from sampling/set noise at 32 problems and cannot
localise the cause. Together: mechanistic proof of target invariance on the
capture build + user-visible quality on the production build at the
operating shape.

**G4 — acceptance (recorded metric, from the G5 runs).** Measured directly
from `/metrics` (`draft_accepted_inputs` / `completed_epochs` — the ratio the
FP8-RESULTS window established) per ladder run, per arm. Expectation (not
result): 0.53 (B) / 0.83 (C). The decision keys on G5's throughput and G2/G3
quality, not on this number; if a measured acceptance deviates by more than 2x
from its expectation, file an investigation (protocol drift or engine
change) — it does not by itself fail or pass the window.

**G5 — throughput at the operating shape (the decision).**
Protocol: `c4_ladder.py` (pinned), production shape — 4 sessions, depth
target 184,000 (→ ~124k actual, pool-limited; trap 26), 64 decode tokens,
temperature 1.0, aggregate decode tok/s per run. **One session on the card,
12 runs, arms interleaved** (normquant3 discipline: cross-day absolutes drift,
so every arm is judged only against same-session A):
`A1 B1 C1 A2 B2 C2 A3 B3 C3 A4` — production (arm A's drop-in) restored and
hash-verified between arm switches via `serve-variant.sh` (every switch
re-runs G0). Health probe after every run: `/v1/models` 200 + model id, a
real completion, VRAM, cumulative page faults for 0000:64:00.0, ExecMainPID
(headp40 probe form).

Decision rule (pre-registered):
- pairing: B1/A1, C1/A1, B2/A2, C2/A2, B3/A3, C3/A3; A4 is the floor anchor;
- resolution: SE = IQR(A-runs)/1.349 over A1–A4, MDE = 2·SE (normquant3: the
  floor is measured at the gate's own resolution — the 1.62 % of that window
  is cited as calibration only, not re-used as a constant);
- **arm X is adopted iff median(X/A pair ratios) ≥ 1 + MDE**, evaluated
  independently for B and C; if both pass, the higher median is adopted; if
  neither passes, **nothing is deployed** and the window is recorded
  REJECTED (recorded, not amended — the normquant-card convention);
- every run must admit 4/4 sessions and complete 64 tokens (a failed run
  voids the ladder);
- **hard crash-stop: any server death during the window — any arm, any run,
  silent or logged — stops everything immediately**: restore production,
  verify it, file an investigation, the ladder is void, the dead arm is not
  retried (the C9 landmine died with no log line; a death past 60K depth at
  `epochs=1` is new territory and is treated as a defect of the window, not
  a retryable flake);
- page faults: the FIRST B run will compile the `g_dsp_*` family (the
  production service has never run them at `draft_depth 0`) — the fault
  count at that first B run is recorded as the compilation baseline; **no new
  faults on any subsequent run** (a new fault in a settled draft walk is a
  real defect, headp40's rule).

## Decision

Deploy iff G0–G4 all pass AND exactly the adopted arm (B or C) exists under
G5's rule. The deploy is the adopted arm's drop-in via `serve-variant.sh`
deploy (config-only: the arm doc, optionally the 30gib budget per the budget
rule), followed by two same-session post runs at the operating shape that
must clear the same floor (0.98 × min(A1..A4 aggregate) — headp40's
post-deploy rule) with 4/4 admission and no new faults. Any post-run failure
→ automatic restore. Otherwise the window ends REJECTED with the recorded
numbers; `draft_depth` stays 0. Either way, production is restored,
hash-verified, and the window dir gets a `RESULTS.md` (numbers, verdict,
rollback state).

## Config delta (exact)

- **The field:** `definition.draft_depth` (integer) in the deploy doc JSON —
  production is `[deploy-root]/deploy-fp8-4x192k-big.json` (sha `50b7453c…`,
  currently `"draft_depth": 0`, with `"continuation_epochs": 1` adjacent —
  both in `definition`). The SDK treats an absent field as 0
  (`configuration.c`), so the arm docs carry the field explicitly.
- **Arm docs:** byte copies of the production doc with ONLY
  `definition.draft_depth` changed (0→1 / 0→2); the driver asserts the diff
  is exactly that one field. Staged under the window scratch dir
  (`[user-home]/drafting-on/`); the production doc and the whole
  `[deploy-root]/Inkling-2-Mini-fp8kv` package tree stay read-only (the window
  changes no package file — the drop-in's `--model=` retarget is the entire
  mechanism, per `serve-variant.sh`'s derive-swap contract).
- **Drop-in:** production `/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf`
  (sha `d000fe82…`) is saved by `serve-variant.sh backup` at window start
  (sha sidecar); arm drop-ins are installed by `serve-variant.sh deploy`
  (swaps exactly `--model=`; the budget rule's `--memory_bytes` swap is the
  pinned exception above).
- **`/v1/status` before (production baseline, recorded at window start):**
  model id, `incarnation`, `registration "ready"`, `status.phase "idle"`,
  `admission "open"`, pool `committed_bytes` / `reserved_bytes` (idle probe,
  no active requests — the probe waits for `active_requests == 0`).
- **`/v1/status` after each arm:** the G1 checks (incarnation +1, ready/idle/
  open, the draft-region committed delta, 4/4 admission).
- **Restore sequence (on any STOP and at window end):** `serve-variant.sh
  restore` (installs the saved production drop-in byte-identical — never
  deletes the variant drop-in: deleting would run the unit's own ExecStart,
  which is the f16 deployment) → daemon-reload + restart → verify program
  hash + `/v1/models` + a real completion → `/v1/status` back to baseline
  (incarnation +1, committed delta vs baseline → 0) → hash-verify the
  installed drop-in against the backup sidecar.

## Boundaries (every card invocation)

- card3 only (`--device=amdgpu://GPU-df296ae94fa9916a`); GPU0 (the vLLM
  production model) never touched.
- `[deploy-root]` read-only for the whole window (no package file is written;
  the only writes are the systemd drop-in via `serve-variant.sh` and the
  window scratch dir).
- every ssh/card action bounded by `timeout`; every driver wraps the service
  in an EXIT trap that restores production (saved drop-in, sha-verified,
  restart, program hash + `/v1/models` + real completion re-check) and
  verifies it (trap 29 form).
- clock state recorded, not compared across sessions:
  `power_dpm_force_performance_level` on card3 read and printed by every
  driver preflight; all G5 runs are same-session against the same-session A
  arm (never a stored number).
- scratch: `[user-home]/drafting-on/` (this window); shared pinned tools
  under `[user-home]/c2/` read-only except the staging of the updated
  `serve-variant.sh` / `drafter_preflight.py` pair into the window scratch
  dir (the `$C2` copy of `serve-variant.sh` predates the `--control` argument
  and is NOT used by this window).

## Relation to prior windows

- `tools/c2/drafter-fp8-20261129/` — STOPped under the aliasing premise; its
  CORRECTION (same day) is the premise of THIS window and is not amended.
  Its "required prep change" (a two-kernel fork) is withdrawn by the
  CORRECTION and is not part of this window: no program change of any kind.
- `tools/c2/headp40-deploy-20261128/` — source of the probe form, the
  restore discipline, the post-deploy floor rule, the page-fault rule, and
  the capture-build floor (0.0).
- `tools/c2/normquant3-card-20261128/` — source of the interleaving +
  measured-resolution MDE rule for G5.
- `tools/c2/swas32-win-20261128/` — the `rules.json` pre-registration
  convention followed here.

## Pins (fail-closed; every driver re-checks)

| artifact | identity |
|---|---|
| live program `llm.loom` (read-only) | `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224` (5,849,037 B) |
| `control.loom` (read-only; stage bindings) | `fb363c74f39b2006ab0b3300c2a88dc7f2270c4f97352e2b3476dd185ba3f65a` (223,545 B) |
| `storage.loom` (read-only; both region geometries) | `5133094f7abd220a5daab1f4a352942af1086791ba7e51dea578b151e1fd173f` (12,753 B) |
| production deploy doc `[deploy-root]/deploy-fp8-4x192k-big.json` | `50b7453cb4e59af4a7ce0de30616a3fc03b88d9ab8e6884e4d2fe06ac0891516` |
| production drop-in `/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf` | `d000fe82c9a55a21da2bee29307aaaf2774c4ee6aef437c3316b30c9796245c0` |
| `serve-variant.sh` (updated; passes `--control`) | `0e9c219ae57e5c9b578f1bc97aca3f1d52a18e986b030ea343ed18fa1f681bb8` |
| `drafter_preflight.py` (binding-aware) | `bc5a2f6c2a3b4e53773cb2f8be7d6e943df67cc57f67dd8d1654b0231a27a41b` |
| `holdout.json` (this window) | `72ff28b48c857e6ff2680888574895f62fac496b986cd4459705a09afa6a1c2a` (32 problems) |
| `c4_ladder.py` ($C2 shared, unchanged) | `572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac` |
| KL corpus `/tmp/kl-entropy.txt` | `030644e77e5e5a2d1358c72e05f019897b2ee0dc3856f565e4df174081cbc4c3` (184,000 tokens) |
| tokenizer `[deploy-root]/Inkling-2-Mini-fp8kv/tokenizer.json` | `a45fdc4e7e66a035de236d2694742fed5645327051caace5f8312013a879f9b1` |
| capture build + KL tooling (`bin/kl-arm.py`, `tools/kl-depth2.py`) | pinned at setup against the headp40 window's proven tooling; the floor A' vs A'' bit-identical is asserted before any candidate is judged |
| health probe | headp40's window-local probe reused (re-pinned at setup); if gone from the card, the driver re-implements its five checks |

## Window files

- `README.md` — this pre-registration (authoritative text).
- `rules.json` — machine-readable gates and decision rule (single source of
  truth for drivers; sha-pinned by setup).
- `holdout.json` — the G3 set (pinned above).
- Drivers (`setup_drafting.sh`, `run-quality.sh`, `run-ladder.sh`,
  `deploy_drafting.sh`) — written at window start, after this pre-registration
  is frozen; they may implement, not amend, the rules above.

## Run order

1. G0 on CPU for all arm docs (this machine, no card).
2. `setup_drafting.sh` (card): pin re-check → backup production drop-in →
   production `/v1/status` baseline → stage arm docs + tooling → health probe.
3. `run-quality.sh` (card): G1 per arm at registration → G2 (capture build,
   A' A'' B' C') → G3 (holdout, A1 A2 B C) → G4 recorded. Any fail → STOP.
4. `run-ladder.sh` (card): G5 — the 12-run interleaved ladder, crash-stop
   rule, floor computation. No arm adopted → window REJECTED, restore, done.
5. `deploy_drafting.sh` (card): the adopted arm's drop-in, two post runs vs
   the same-session floor, automatic restore on any miss.
