# draft195-20261129 — dual-agent 196k drafting window

Pre-registered 2026-11-29. Decides whether the deployed Inkling-2-Mini-fp8kv
package (`113c95b7adade…`, config-only — no new bundle) enables drafting at
the operating shape **2 concurrent sessions × 196,608 tokens**. The machine-
readable pre-registration is `rules.json` (pins, gates, thresholds); this
file is the human summary. The driver is `driver.py`; `kl_window.sh` is the
card-side helper for G2 (headp40's proven protocol, parameterized).

## Arms (config delta = ONE field)

| arm | `definition.draft_depth` | deploy doc |
|---|---|---|
| A (baseline) | 0 | the production doc itself (sha `50b7453c…`) |
| B | 1 | `arm-docs/deploy-fp8-4x192k-big.draft1.json` (`8e215041…`) |
| C | 2 | `arm-docs/deploy-fp8-4x192k-big.draft2.json` (`061b6f95…`) |

B/C docs are the production doc with **only** `draft_depth` changed
(deep-diff == 1 field, verified). `continuation_epochs` pinned 1 (epochs 2
crashes silently past 60K; this run is entirely past 60K). Depth 4 excluded
(measured regression). Every doc is G0-preflighted by
`bin/drafter_preflight.py` (binding-aware, region-vs-binding), re-run inside
`serve-variant.sh` before every systemd step.

## Budget (ledger's measured model, 2026-11-29)

Row charge scaled from the ledger's two measured 4-session points (4×124,430
→ 4.63 GiB; 4×190,000 → 6.17 GiB): slab = N·base + 6,304.6 B/tok · Σdepths,
base 0.4269 GiB/session. The charge exceeds the 4,096 B/token incremental
figure because the row-slab attribution carries the workspace pairing
ambiguity (that is the task's "row slabs larger than the incremental
figure"). 196,608 is a mild extrapolation (+6,608 tokens past the 190k
point). No 2-row workspace measurement exists: expected = per-row linearity
[2.04, 2.31] GiB, conservative bound = the measured 4-row max 4.61 GiB.
Draft region = 2 planes × 2,048 B × 393,216 positions = **1.50 GiB**
committed (B/C only) + drafter weights 0.375 GiB.

| component | GiB |
|---|---|
| weights | 16.19 |
| storage | 0.14 |
| rows (2 × 196,608) | 3.16 |
| workspace (expected / conservative) | 2.30 / 4.61 |
| draft region + drafter weights (B/C) | 1.875 |
| **total A (expected / conservative)** | **21.80 / 24.10** |
| **total B/C (expected / conservative)** | **23.68 / 25.98** |
| **spare at 28 GiB (expected / conservative)** | A: **6.20 / 3.90** · B/C: **4.32 / 2.02** |

Every total (both columns) leaves ≥ 0.5 GiB spare — the G1 floor — so **no
pool growth is pre-registered**. If G1's measured numbers show an arm does
not fit, growing the pool or draft region is an OPERATOR DECISION and the
window stops there (drafting-on's auto-30gib rule is deliberately NOT
carried in).

## Shape (BENCHMARK-METHOD §0)

2 sessions, 196,608 tokens each, 64 decode tokens, temperature 1.0, seed 7,
per-run unique prompt salt. `cached_tokens` recorded per session; **any
non-zero value refuses the run** (`PREFIX_CACHE_REFUSED` — a cached prefill
is a confound). Aggregate = sum of per-session decode tok/s (c4_ladder's own
definition). The G3 holdout is the documented exception (temperature 0,
greedy, for byte-deterministic repeats).

## The one command

```
python3 tools/c2[user-home]/draft195-20261129/driver.py run
```

Sequence (fail-fast; any refusal restores production first, then records):

0. CPU preflight (pins, budget arithmetic, arm-doc deep-diffs, G0 ×3,
   instrument hunk-match, serve-variant selftest) — no card contact
1. stage: upload pinned files to `[user-home][user-home]/draft195`, verify every sha
   on the card; corpus + production drop-in + production doc must be pinned
2. baseline card state (`rocm-smi --showuniqueid --showmeminfo vram`,
   parsed by unique id — trap 43; qwen unit state) + quiescent `/v1/status`
3. backup the production drop-in (`serve-variant.sh backup`, sha must equal
   the pinned `d000fe82…`)
4. **G2** — L2 logit bit-identity: `kl-arm.py patch` builds A'/B' from the
   deployed program (A = B; identity manifest asserted), capture A', B', C',
   A'' via `kl_window.sh` (second drop-in `10-draft195kl.conf`, port 8405,
   pool 26 GiB; production drop-in restored byte-identical + hash-verified
   after every capture; 184k pinned corpus, 360-row check). Floor A' vs A''
   and A' vs B'/C' must give `kl_mean == 0.0` **exactly**
5. **G3** — holdout (32 problems, pinned, 16 arithmetic machine-verified):
   A1, A2, B, C, 2×16, temp 0. Floor: A1 == A2 on all 32. Per arm: ≥ 30/32
   and ≥ A1 − 2. A1 < 30 ⇒ miscalibrated, stop
6. **G5 ladder** — A1 B1 C1 A2 B2 C2 A3 B3 C3 A4 (one card session;
   production restored + hash-verified between B/C and A; `card-run` reuses
   `tools/c2/c4_ladder.py` unmodified, pinned sha, `--nsess 2`; health probe
   after every run: models, real completion, VRAM, cumulative page faults for
   0000:64:00.0, ExecMainPID)
7. decision; conditional deploy of the adopted arm + 2 post runs
8. ALWAYS restore + verify (program sha + prepare sha + `/v1/models` + a
   real completion + quiescent status); on SHIP, the adopted arm is
   re-deployed as the final state, verified the same way
9. `RESULTS.md` + `RESULTS.json` in this directory

## Gate thresholds (summary; `rules.json` is authoritative)

- **G0**: preflight exit 0 per arm (A advisory — drafting off). Fail ⇒ STOP,
  no card contact for that arm
- **G1** (per arm, quiescent, both probes idle/open/ready): B/C incarnation
  exactly +1; draft charge (Δcommitted **or** Δreserved vs the last
  production status) in [0.95×1.50, 1.15×1.875] = [1.425, 2.156] GiB, the
  other channel not also large, primary component < 0.05 GiB moved; 2/2
  admission; peak in-flight committed ≤ 27.5 GiB (spare ≥ 0.5) else
  `G1_SPARE_BELOW_FLOOR` ABORT
- **G2**: `kl_mean == 0.0` exactly (floor + both arms). Otherwise the
  instrument/restore is contaminated or a drafter write landed in the target
  region ⇒ REJECT + investigation
- **G3**: as above
- **G4**: acceptance (`draft_accepted_inputs`/`draft_proposed_tokens`
  deltas) vs expectation B 0.53 / C 0.83 (prior session, 124k — expectation
  only). Outside [E/2, 2E] ⇒ file an investigation; recorded, not fatal
- **G5**: SE = IQR(A1..A4)/1.349 (type-7), MDE = 2·SE; adopt an arm iff its
  median pair ratio (B_i/A_i) ≥ 1 + MDE; both ⇒ higher median; neither ⇒
  REJECTED, nothing deployed. Any server death stops everything (restore,
  investigate, ladder void, no retry). First B run compiles the `g_dsp_*`
  family: its cumulative page-fault count is the baseline; no new cumulative
  faults on any later run

## Restore discipline

`serve-variant.sh` is the **only** deploy/restore path (no second path is
invented). The production drop-in is backed up sha-verified at step 3; every
restore is byte-identical (sha-verified) + hash-verified (program sha,
`/v1/models`, a real completion, quiescent status). **A failed restore voids
the window** (`REJECTED-VOID-RESTORE`; operator restores by hand from
`[user-home][user-home]/draft195/backup/10-variant.conf`). The qwen card
(`0x4797dac4c488b2e2`) is observed, never touched.

## The two things most likely to invalidate the run

1. **G2 floor contamination** — the L2 instrument or the restore/capture
   cycle not being bit-deterministic (any nonzero A' vs A'' `kl_mean` voids
   the window before any arm is judged)
2. **A server death past 60K depth** — draft walks at 196k with epochs=1
   never ran on the production service; a death (silent or logged, any arm)
   voids the ladder and is a defect to investigate, not a retryable flake

## Known ambiguities (pre-registered)

- **G2 capture doc `draft_depth` field**: the sequence-preset capture doc
  carries the arm's `draft_depth` so A' vs B'/C' tests the drafter actually
  materialised. If the sequence preset **rejects** the field, the driver
  retries ONCE without it (named degradation `G2_CAPTURE_DOC_DEGRADED`,
  recorded in RESULTS.md); G2 then becomes the restore-determinism audit and
  aliasing screening rests on G1's measured materialisation + the page-fault
  audit + G3 + G5
- The 2-row workspace is a derivation (expected per-row linearity,
  conservative = measured 4-row max), not a measurement

## Acceptance (CPU only — nothing fired at the card)

```
python3 tools/c2[user-home]/draft195-20261129/driver.py --selftest     # 56/56
python3 tools/c2[user-home]/draft195-20261129/driver.py preflight      # PASS
python3 bin/drafter_preflight.py --selftest                 # 39/39
bash bin/serve-variant.sh selftest                          # PASS
```
