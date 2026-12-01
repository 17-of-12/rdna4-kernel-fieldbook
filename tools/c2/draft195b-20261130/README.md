# draft195b-20261130 — dual-agent 196k drafting window, corrected G5

Pre-registered 2026-11-30. **New window, not an amendment** (the
normquant2→3 precedent): run 10 of `draft195-20261129` produced a real,
fully valid result — G1/G2/G3/G4 all pass, paired ratios B 1.2839 / C
1.4627 — and was REJECTED only by G5's construction. The machine-readable
pre-registration is `rules.json` (pinned package state, gates, thresholds);
this file is the human summary. The driver is `driver.py`; the card-side
machinery (`kl_window.sh`, `c4_ladder.py`, `serve-variant.sh`,
`drafter_preflight.py`, `health_probe.py`, holdout, corpus) is reused
unmodified and sha-pinned exactly as in draft195.

**Pre-registration revision (firings 1–2 voided, NO measurement taken).**
Firings 1 and 2 hit a construction bug in this pre-registration: it
promised a fresh scratch `[user-home][user-home]/draft195b/`, but the pinned,
unmodified `kl_window.sh` hardcodes `ROOT=[user-home][user-home]/draft195`.
Firing 1: its `doc` subcommand wrote the capture doc into the old dir and
`deploy` refused on the new-dir path. Because no data existed, the
pre-registration was REVISED (not amended post-data): the run-1-era
scratch was archived to
`[user-home][user-home]/draft195-20261129-evidence` (backup sha `d000fe82…`
re-verified byte-identical; `fix-proposal-counts` provenance preserved)
with the intent to revert the stage to the proven path. Firing 2: the
STAGE revert was lost in a failed (atomic, all-or-nothing) edit batch —
the deviation text landed, the STAGE line did not — so the run staged to
`[user-home][user-home]/draft195b` while `kl_window.sh` looked for its backup at
the (archived) ROOT; `deploy` and the kl restore both refused
`NO_BACKUP`, and the driver's own finally-block restore
(serve-variant.sh from the staged backup) restored + verified production.
Fix now verified in the file: stage = `[user-home][user-home]/draft195` (the
proven path the pinned helper expects); `kl_window.sh` byte-identical.
Voided records: `RESULTS.run1-void.md/.json`, `RESULTS.run2-void.md/.json`;
no gate, threshold, arm, shape or order changed (deviation
`G2_SCRATCH_ROOT_CONSTRUCTION`).

## What changed vs draft195 (and why)

1. **G5's statistic is fixed and dimensionless** (the whole point of this
   window). Run 10's gate was `1 + MDE` with `MDE = 2·IQR(A1..A4)/1.349`
   computed on the **absolute** A-run tok/s spread (0.5856 tok/s) — an
   absolute quantity added to a dimensionless 1, against a ratio statistic.
   The cited normquant3 precedent is **relative** (IQR of the ratio
   distribution → 1.62% → gate 1.0162). The corrected, pre-registered
   construction:

   - **Decision statistic, per arm:** `R_arm = median_i(X_i/A_i)` over the
     three paired runs (B1/A1, B2/A2, B3/A3; likewise C). Dimensionless.
   - **Resolution (relative, from the measurement itself):**
     `MDE_arm = 2·IQR(R_arm ratios)/1.349` (type-7 quartiles, over that
     arm's own three paired ratios — the normquant3 discipline applied to
     the ratio distribution).
   - **Gate:** `gate_arm = 1 + MDE_arm`. Dimensionless: 1 + a ratio-scale
     quantity.
   - **Decision:** adopt an arm iff `R_arm >= gate_arm`; both clear ⇒ the
     higher median (the pre-registered cost argument below resolves it);
     neither ⇒ REJECTED, nothing deployed, recorded not amended.
   - **Unit check (driver selftest, a regression test for the exact
     defect):** (a) scale invariance — multiplying every tok/s in the
     ladder by 10 leaves every ratio, MDE, gate and the adopt decision
     bitwise identical (an absolute-tok/s term would break this); (b)
     feeding run 10's exact ladder must give gates in (1, 1.1) where the
     old absolute construction gave 1.5856.

   The A-run spread is still recorded in RESULTS but plays **no role** in
   the gate (A remains the pairing anchor and A4 the floor anchor).

2. **Package-state watcher (NEW).** The package base moved under runs 9
   and 10: a concurrent agent deployed the 14-arg `@publish_epoch`
   proposal-counts fix into `[deploy-root]/Inkling-2-Mini-fp8kv` on
   2026-11-30 02:46–02:53 (that collision voided run 9's C-seq capture,
   discovered by post-mortem). The driver now sha256s the five program
   files (`control.loom`, `service.loom`, `storage.loom`, `prepare.loom`,
   `llm.loom`) at window start, before **every** arm deploy, before
   **every** production restore, and before the decision; **any** change
   vs the pre-registered pins Voids the window (`PACKAGE_STATE_CHANGED`).
   This check would have caught the run-9 collision at the first
   between-arm sha instead of at post-mortem.

3. **Pins moved with the package.** The pre-registered package state
   (read from the card 2026-11-30, at pre-registration time):

   | file | sha (2026-11-30) | vs draft195 |
   |---|---|---|
   | `control.loom` | `ebe653e0ea8841…` | **moved** — 14-arg `@publish_epoch` (the G4 root-cause fix) |
   | `service.loom` | `a390abcfc00a5cd0…` | **moved** — same fix (decl + wrappers) |
   | `storage.loom` | `5133094f7abd22…` | unchanged |
   | `prepare.loom` | `3a111c8a5efd82…` | unchanged |
   | `llm.loom` | `113c95b7adade7…` | unchanged |

   The L2 instrument hunks were re-verified 2026-11-30 against the new
   `control.loom` (5/5) and `service.loom` (1/1) — every hunk exactly
   once. `kl_window.sh`'s `prod_check` pins only `llm.loom` +
   `prepare.loom` (both unchanged), so it is reused unmodified.

4. **Run 10 carried as PRIOR, never as data.** Its records (pinned
   `RESULTS.json` sha `73676848…`) are loaded by the driver and printed
   into RESULTS.md as expectation only. The decision is made on THIS
   window's fresh ladder.

## Pre-registered numbers (before any new measurement)

- **Expectation (run 10, prior only):** B median ≈ 1.2839 (ratios
  1.2831/1.3590/1.2839), C median ≈ 1.4627 (1.4418/1.4627/1.5327);
  acceptance B 0.75/0.8235/0.7222, C 0.6161/0.6161/0.6792.
- **Gate:** the formula above, evaluated on this run's ratios. If the new
  run reproduces run 10's ratio spreads, the formula takes the values
  `gate_B = 1 + 2·0.03795/1.349 = 1.0563` and `gate_C =
  1 + 2·0.04545/1.349 = 1.0674` — stated as the **run-time expectation of
  the formula's output**, not as a copied threshold.
- **Decision:** adopt the higher of B/C that clears its gate. **Both
  clear ⇒ C**, unless the stated cost argument says otherwise. The cost
  argument, named now: the only nameable per-arm cost difference is draft
  **acceptance** (run 10: C lower, 0.62–0.68, than B, 0.72–0.82). **Memory
  is identical by construction** — both arms pay the same 2-plane
  1.50 GiB draft region (sized by the 2×196,608 target shape, not by
  `draft_depth`) and the same 0.375 GiB drafter weights — so memory
  cannot argue for B. The acceptance argument does not fire: the G5
  statistic is the end-to-end measured tok/s ratio (C's verify cost is
  already inside its 97.77–103.75), and G4 (acceptance) is
  pre-registered recorded-only — promoting it to a decision input here
  would be an uncalibrated amendment. Hence **both clear ⇒ C**; if C's
  fresh acceptance lands outside [0.415, 1.66] that is the pre-registered
  INVESTIGATION, still not a decision input.

## What is carried over unchanged

Arms (A = production doc, B = depth 1, C = depth 2, epochs pinned 1,
depth 4 excluded), shape (2 sessions × 196,608 × 64 decode, temp 1.0,
seed 7, per-run salt, cached_tokens refusal), budget (no pool growth
pre-registered; 28 GiB pool, `--memory_bytes` untouched), G0 (preflight
per arm), G1 (registration/charge/spare/admission/metrics — including the
two named run-10 deviations, now measured facts), G2 (L2 bit-identity,
headp40 protocol, second drop-in :8405, pool 26 GiB), G3 (32-problem
holdout, 2×16, temp 0), G4 (acceptance recorded, expectation B 0.53 / C
0.83), ladder order `A1 B1 C1 A2 B2 C2 A3 B3 C3 A4`, per-run health
probe + card state (both GPUs by unique id, trap 43; qwen unit observed,
never touched), per-case timeouts (trap 29), crash-stop (server death =
defect, not flake; ladder void; no retry), page-fault audit (first B run
compiles `g_dsp_*`; no new cumulative faults after), post-deploy floor
(≥ 0.98·min(A)), and the restore discipline: `serve-variant.sh` is the
ONLY deploy/restore path, the production drop-in (`d000fe82…`) is backed
up sha-verified and every restore is byte-identical + hash-verified.

## The one command

```
python3 tools/c2[user-home]/draft195b-20261130/driver.py run
```

(0) CPU preflight (pins — including the five package pins and the prior
record — budget, arm-doc deep-diffs, G0 ×3, instrument hunk-match,
serve-variant selftest) → (1) stage to scratch
`[user-home][user-home]/draft195/` (the pinned kl_window.sh's hardcoded ROOT; run-1-era contents archived, see revision note) + verify every sha on the card →
(1b) **package-state watcher, window start** → (2) baseline card state +
status → (3) backup the production drop-in (sha == pinned `d000fe82…`) →
(4) G2 → (5) G3 (watcher before every arm deploy + the end restore) →
(6) G5 ladder (watcher before every arm deploy, every between-arm
restore, and before the decision) → decision → conditional deploy + 2
post runs → ALWAYS restore + verify → (on SHIP) verified re-deploy of the
shipped arm (drop-in sha recorded) → RESULTS.md + RESULTS.json.

## Acceptance (CPU only — nothing fired at the card)

```
python3 tools/c2[user-home]/draft195b-20261130/driver.py --selftest
python3 tools/c2[user-home]/draft195b-20261130/driver.py preflight
```
