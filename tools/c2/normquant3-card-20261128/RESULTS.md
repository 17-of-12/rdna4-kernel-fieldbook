# normquant3-card-20261128 — RESULTS: fixed soak gate PASS, normquant DEPLOYED

Date: 2026-11-28 (12:05–12:55 UTC). Card: GPU 1 only (`0000:64:00.0` /
`GPU-df296ae94fa9916a`). Scratch: `[user-home]/nqwin3` (trap 22).
Pre-registered contract: `rules.json` (committed 611afcb before any card
invocation; trap 20). Design rationale: `NOTES.md`.

## Verdict

**DEPLOYED.** Live program is now `113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224`
(normquant, 5,849,037 B) + `prepare.loom` `3a111c8a…` (untouched). Deployed
2026-11-28 12:47 UTC. Rollback file:
`[user-home]/deploy/llm.loom.pre-nq3.20261128T124711Z` (sha `9a074ca9…`,
sha256 sidecar). Ledger updated: `lean-kernel/docs/34-DEPLOYMENT-LEDGER.md`
row 1; `deploy-ledger-check.sh` **OK**.

This window deploys the **normquant2 card WIN** (median ratio 0.6577, unamended
— trap 20/24): its non-deploy was a resolution limit of the old 2-sample
min-of-2 soak floor, not a physics result.

## 0. Equivalence re-verification (host-side + card)

| step | result |
|---|---|
| re-derive: live `9a074ca9…` (fetched read-only) + pinned `make_norm_q8.py` (selftest ok) | `113c95b7…`, 5,849,037 B — **matches staged candidate** |
| G1 walk capbuf dumps re-hashed (both arms) | both = recorded `75b5a905…` (**byte-identical**) |
| all 918 per-cap shas re-verified from `caps_manifest.json` | **0 mismatch** |
| gate-8 pairs × (h, xq) re-diffed cross-arm | 16 files, **0 differing bytes** |
| G2a on card (pinned prompt, greedy, 3 reps/arm, arms freshly restarted) | **byte-identical cross-arm** (299 B content each, usage equal, finish stop ×6) |

## 1. Soak gate (the fixed instrument) — PASS

Ladder: burn-in restart, then **8 interleaved c4 runs** (ctrl-1, var-1, …,
ctrl-4, var-4) at depth target 184000 (~124,435 actual; 4 sessions, 64
decode, temperature 1.0, per-run salt, cached_tokens zero), one serve-variant
drop-in swap between every run (production program file never touched; the
variant arm served the hardlinked scratch package). Health probe × 10.

| pair | ctrl tok/s | var tok/s | ratio |
|---|---:|---:|---:|
| 1 | 127.54 | 127.58 | 1.000314 |
| 2 | 127.64 | 128.76 | 1.008775 |
| 3 | 129.78 | 128.30 | 0.988600 |
| 4 | 123.20 | 128.54 | 1.043344 |

Gate (computed by `soak_analyze.py` strictly from `rules.json`):

- m = median(r) = **1.004544** (+0.45% vs same-session control median 127.590)
- measured pair-ratio IQR = **2.00%** → s_r = IQR/1.349 → SE_m = 0.545948·s_r
  = 0.8165% → **MDE = 1.62%**
- floor = 1 − MDE = **0.983785** (= 125.521 tok/s)
- **m = 1.004544 ≥ 0.983785 → PASS** (all 10 healths healthy; G2a passed;
  all 8 runs present, cached_tokens all zero; no session-noise flag)

**Resolution statement (as printed by the analyzer):** "measured pair-ratio
IQR = 2.00%; this gate resolves a relative throughput difference of
MDE = 1.62% at 50% power (2×MDE = 3.24% at ~98% power); differences smaller
than 1.62% are NOT resolvable in this session."

**What this says about the two prior fusion windows** (swas32 pre runs ~1.6%
below control median; normquant2 pre runs ~2.7% below — both in the wrong
direction for a gain): the paired, interleaved design **resolves it — the
delta was non-interleaved session drift, not a transfer effect.** This
session's pair ratios straddle 1.0 (three above, one at −1.1%) with IQR 2.00%,
and the candidate sits at parity-to-slightly-faster (m = +0.45%, below the
1.62% resolution, so *not* measurably faster — `measurably_faster: false`).
For every future fusion candidate, the same gate applies: the old
pre-vs-control comparison should no longer be read as an effect; only the
paired median at its stated MDE counts.

## 2. Deploy (AGENTS.md §1 clause)

Backup (+sha sidecar) → `.new` + `mv` (atomic) → restart → verify (program
hash, `/v1/models`, real completion, VRAM 27.6 GB, page faults) →
sanity-32k → postsoak-1/2 (two consecutive ~124k runs, no restart between —
trap 23) → keep rule:

| checkpoint | value | gate | result |
|---|---:|---|---|
| sanity-32k | 131.73 tok/s | rc=0 | ok |
| postsoak-1 | 134.84 tok/s | ≥ 121.999 (0.95 × median var, same-session same-artifact) | **ok** |
| postsoak-2 | 129.20 tok/s | ≥ 121.999 | **ok** |
| page faults (0000:64:00.0, cumulative) | 134 → 134 (soak-0, sanity, postsoak-1/2) | no new | ok |
| healths (pre, pre-deploy, soak-0, sanity, postsoak-1/2) | all healthy | all | ok |
| drop-in | production copy, sha-verified | untouched | ok |
| prepare.loom | `3a111c8a…` before = after | byte-identical | ok |

**Keep rule met → DEPLOYED, no rollback needed.** Post-deploy throughput is
*above* the pre-deploy variant median (128.19), consistent with a faithful
install of a bit-exact program (the floor is a breakage gate by design).

## 3. Trap 29 (traps proven by killing dry runs)

- `--drykill` (service stopped, driver SIGTERM): INT/TERM backstop started
  the service, undrained, verified production active + real completion
  (12:14:58Z → 12:15:09Z). No "FALLEN THROUGH".
- `--dryfail` (deliberate failure after stop): ERR backstop did the same
  (12:15:24Z → 12:15:35Z). No "FALLEN THROUGH".
- (First `--drykill` attempt failed *before* the stop — `measure_span.py`'s
  `fixture_program` dependency was missing from the staging; the backstop
  caught it and verified production. Fixed by staging + re-pinning the
  window tree (8 files, commit 5cd165f).)

## 4. Instrument repairs in this window (documented, not hidden)

1. **`soak_analyze.py` verdict computation crashed on the real ladder data**
   (dict-literal self-reference: `out["floor_tok_s"]` inside the very literal
   that defines it; and G2a canonicalization of unhashable `usage` dicts).
   The crash happened **before any verdict was written**; the ladder data
   (8 runs + 10 healths + G2a) were recorded intact. The fix is a mechanical
   bug repair — the pre-registered formula (median, IQR/1.349, c₄ = 0.545948,
   MDE = 2·SE, PASS iff m ≥ 1−MDE) is byte-identical — the analyzer was
   self-tested on both verdict paths locally, re-pinned (commit 19ee99d), re-staged, and re-run on the **same recorded ladder data**.
2. First drykill: missing `fixture_program` (see §3).

No rule, floor, or formula was adjusted after seeing data.

## 5. Artifacts

- `rules.json` — the pre-registered contract (soak gate, equivalence
  re-verification, timing carry-over rationale, keep rule, deploy clause,
  boundaries)
- `window-nq3.sh` — driver (phases: `--phase-reverify`, `--drykill`,
  `--dryfail`, `--phase-soak`, `--phase-deploy`; ERR + INT/TERM backstops)
- `soak_analyze.py`, `g2a_probe.py`, `reverify_caps.py`, `measure_span.py`,
  `fixture_program.py`, `caps_manifest.json`, `window_pins.json`
- `results/` — `reverify_caps.json`, `predeploy_verdict.json` (PASS),
  `deploy_verdict.json` (DEPLOYED), `runs/` (8 c4 runs, 10+ health probes,
  G2a reps), `logs/` (window-nq3.log, soak-run.log, deploy-run.log)

## Friction

- The old gate's failure mode (min-of-2 floor under non-interleaved runs)
  only became visible *after* the normquant2 card WIN — the instrument now
  costs ~1 ladder (≈25 min of service time) and reports its own resolution,
  so the class of "floor miss vs effect" ambiguity should close for future
  windows; if a session's IQR exceeds 2.47% the gate will say it cannot
  resolve 2% rather than pretending.
- `measure_span.py`'s hidden import (`fixture_program`) bit the staging:
  window trees should stage by *import closure*, not by file list.
- The soak phase's "serving variant: llm=…" log line prints the (never
  touched) production file hash, which reads as if the variant didn't load;
  the serve-variant verifier lines above it print the *running* program sha
  and are the authoritative ones. Cosmetic.
