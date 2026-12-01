# draft195b window results (2026-11-30) — corrected G5

- started: 2026-11-30T11:16:59Z  finished: 2026-11-30T13:00:14Z  duration: 1.721 h
- verdict: **SHIPPED C**
- restore verified: True

## Prior record (run 10 — expectation ONLY, never the decision data)

- source: tools/c2[user-home]/draft195-20261129/RESULTS.json (run 10), pinned sha 736768481fe4b9b0…; verdict: REJECTED
- ladder tok/s: {"A1": 67.81, "A2": 68.18, "A3": 67.69, "A4": 66.96, "B1": 87.01, "B2": 92.66, "B3": 86.91, "C1": 97.77, "C2": 99.73, "C3": 103.75}
- paired ratios: {"B": [1.2831, 1.359, 1.2839], "C": [1.4418, 1.4627, 1.5327]}
- medians: B 1.2839 / C 1.4627; acceptance: {"B": {"B1": 0.75, "B2": 0.8235, "B3": 0.7222}, "C": {"C1": 0.6161, "C2": 0.6161, "C3": 0.6792}}

| run | aggregate tok/s | acceptance | wall s |
|---|---|---|---|
| A1 | 67.09 | None | 97.6 |
| A2 | 67.08 | None | 97.5 |
| A3 | 67.04 | None | 97.5 |
| A4 | 69.15 | None | 97.5 |
| B1 | 87.3 | 0.7746 | 96.2 |
| B2 | 90.28 | 0.8116 | 96.1 |
| B3 | 92.92 | 0.8788 | 96.0 |
| C1 | 100.12 | 0.6364 | 95.8 |
| C2 | 98.21 | 0.6364 | 95.9 |
| C3 | 99.71 | 0.6364 | 95.7 |

## G5 — corrected dimensionless gate

- formula (pre-registered): R_arm=median(X_i/A_i); MDE_arm=2*IQR(R_arm)/1.349 (type-7, relative); gate_arm=1+MDE_arm; adopt iff R_arm>=gate_arm; both => higher median
- run-time values: B ratios [1.3012, 1.3459, 1.386] median 1.3459, IQR 0.04240, MDE 0.06286, gate 1.06286, pass True
- run-time values: C ratios [1.4923, 1.4641, 1.4873] median 1.4873, IQR 0.01413, MDE 0.02094, gate 1.02094, pass True
- A absolute spread (recorded only, no role in the gate): IQR 0.53500 tok/s
- adopt: C

- post-deploy: {"runs": [97.52, 97.1], "floor": 65.6992}

## Shipped config (final live state)

- definition.draft_depth = 2 (arm C); doc arm-docs/deploy-fp8-4x192k-big.draft2.json (sha 061b6f95468ff5f2…); program 113c95b7adade76d… (unchanged bundle)
- drop-in on card: sha a5ec832a0f11e19ea9649391f20a98639a8d4f6a4cd7aae70efb6afe9a8c712c
- restore path: [user-home][user-home]/draft195/backup/10-variant.conf (byte-identical production drop-in, sha d000fe82c9a55a21…); cmd: bash [user-home][user-home]/draft195/tools/serve-variant.sh restore --from [user-home][user-home]/draft195/backup/10-variant.conf

## Package-state watcher (NEW, draft195b)

- checks: window-start, pre-deploy:g3-A1, pre-deploy:g3-A2, pre-deploy:g3-B, pre-deploy:g3-C, pre-restore:g3-end, pre-deploy:g5-A1, pre-deploy:g5-B1, pre-deploy:g5-C1, pre-restore:g5-A2, pre-deploy:g5-A2, pre-deploy:g5-B2, pre-deploy:g5-C2, pre-restore:g5-A3, pre-deploy:g5-A3, pre-deploy:g5-B3, pre-deploy:g5-C3, pre-restore:g5-A4, pre-deploy:g5-A4, pre-restore:g5-end, pre-decision, pre-deploy:decision-C, pre-restore:final, pre-deploy:ship-C
- window-start shas (== pre-registered pins): control.loom ebe653e0ea88…; llm.loom 113c95b7adad…; prepare.loom 3a111c8a5efd…; service.loom a390abcfc00a…; storage.loom 5133094f7abd…


## Named deviations (recorded, not amended — carried from draft195 run 10)

- **G1_INCARNATION_PER_PROCESS** — rules.json pre-registers 'B/C: loom.incarnation exactly +1'; measured on the card 2026-11-29 loom.incarnation is a per-process counter (two distinct processes both report 1), so +1 is impossible across a restart. Enforced instead: ExecMainPID must CHANGE across a B/C deploy (and be unchanged for A), plus the unchanged registration/phase/admission checks; for B/C the in-band draft-charge delta independently proves the new config materialised.
- **G1_DRAFT_CHARGE_CHANNEL** — rules.json pre-registers the draft charge as a parameters.* byte delta in [1.425, 2.156] GiB; measured run 6 + diag: parameters.* carries only parameter tensors (B-A = 0.3635 GiB reserved = drafter weights, all phases) and the 1.50 GiB draft region appears in no byte channel — its registration trace is the pool_capacity carve-out (1,835,008 -> 1,468,000 token slots, measured) and its in-flight operation the draft walk (93.4 vs 67.2 tok/s, measured). Charge measured as drafter-weight component (parameters.*.reserved delta) + pre-registered region geometry (1.50 GiB) against the unchanged band.
- **G3_HOLDOUT_REQUEST_FIX** — Run 7's G3_MISCALIBRATED void (A1 0/32) was a runner defect, not a set miscalibration: the holdout worker used raw urlopen(url, bytes) — no Content-Type header — and the service rejected every request with 415 (measured: all 32/32 problems x all 4 arms, including production). Fixed to the proven c4_ladder.py Request+Content-Type pattern (A/B tested on the card: 415 without, 200 with). max_tokens raised 32 -> 512 (unpinned by the pre-registered shape; the production model is a reasoning model — measured 41 tokens for '7*8', content empty at 32, '56' at 256). No pre-registered rule changed: set, shape, scoring, floor, pass_per_arm and miscalibration are all as written.
- **G4_METRICS_SCHEMA2** — Measured on the card 2026-11-30 (diagB 001-046): a draft-enabled incarnation's observation payload flips from schema 1 (idle: full field set incl. draft_proposed_tokens) to schema 2 (in-flight AND post-run: draft_proposed_tokens omitted, draft_accepted_inputs retained and incrementing) and does not revert until the next incarnation; the no-drafter production incarnation always reports schema 1 with both counters (0). The pre-registered G4 acceptance ratio (draft_accepted_inputs / draft_proposed_tokens from /metrics deltas) is therefore unmeasurable on the draft arms while the engine drops the counter. G4 is pre-registered as recorded, not a pass/fail gate (outside-band => investigation); the G5 decision is tok/s-based (median pair ratio vs 1+MDE) and consumes no acceptance. g1_metrics (presence) is adapted to the measured states: accepted in before+after, proposed in before (idle). The engine reporting defect is filed as an investigation after the run. No pre-registered gate threshold changed. ROOT CAUSE FOUND + FIXED (concurrent fix, 2026-11-30 ~07:45Z, [user-home][user-home]/draft195/fix-proposal-counts/README.md): the deployed program's 13-arg @publish_epoch makes the engine's model.c read proposal_count = UINT32_MAX for every verified span -> telemetry marks proposal_counts_known=false -> statistics.c emits legacy topic v2 (schema 2) permanently. Program-side fix: 14-arg publish_epoch (control.loom writes per-span proposal counts; service.loom decl + wrappers), lint/compile-validated, live-smoke-validated on 8406 with draft_depth 1. Deployed to [deploy-root]/Inkling-2-Mini-fp8kv/program/ (control sha ebe653e0ea884177987f…, service sha a390abcfc00a5cd0a296…) — the production base package; the next production restart loads it (verify at restore). Run 9's C-seq void was this fix mid-deploy colliding with the capture window (their control deploy dropped the seq-package @prepare_request definition); kl-patch-seq rebuilds the definition and the rebuilt caps service sha b1c75c8e73e247da matches their README byte-for-byte. Draft arms therefore run the fixed program and G4 acceptance IS measurable this run (g4_acceptance records the ratio vs the expectation band; schema-2 fallback path retained). (That README now lives under the archive path named in G2_SCRATCH_ROOT_CONSTRUCTION below.)
- **G2_SCRATCH_ROOT_CONSTRUCTION** — Firings 1 AND 2 (both voided by G2's fail-closed refusal at the first capture deploy — before any capture, holdout or ladder run; NO measurement taken): the draft195b pre-registration promised a fresh scratch [user-home][user-home]/draft195b/, but the pinned, unmodified kl_window.sh hardcodes ROOT=[user-home][user-home]/draft195. Firing 1: its `doc` subcommand wrote the capture doc into the old dir and `deploy` refused on the (correct) new-dir path (FileNotFoundError doc-A.json). The pre-registration was REVISED (not amended post-data — no data existed): the run-1-era scratch archived to [user-home][user-home]/draft195-20261129-evidence (backup sha d000fe82… re-verified byte-identical; fix-proposal-counts provenance preserved) with the intent to revert STAGE to the proven path. Firing 2: the STAGE revert was lost in a failed (atomic, all-or-nothing) edit batch — the deviation text landed, the STAGE line did not — so the run staged to [user-home][user-home]/draft195b while kl_window.sh looked for backup at the (archived) ROOT: deploy and the kl restore both refused NO_BACKUP; the driver's own finally-block restore (serve-variant.sh from the staged backup) then restored + verified production (incarnation 1). Fix now verified in the file: STAGE = [user-home][user-home]/draft195 (the proven path the pinned helper expects); kl_window.sh byte-identical (pin ca027fe0… unchanged). Voided records: RESULTS.run1-void.md/.json, RESULTS.run2-void.md/.json; firing 1's partial scratch remains on the card at [user-home][user-home]/draft195b, and the doc-A.json that write_doc left in the recreated ROOT was removed before firing 3. No gate, threshold, arm, shape or order changed.
- G2: {"floor": 0.0, "arms": {"B": 0.0, "C": 0.0}, "code": "G2_PASS", "ok": true, "degraded": true, "detail": "all comparisons bit-identical [degraded: capture docs ran without draft_depth]"}
- G3: {"ok": true, "code": "G3_PASS", "a1_score": 32, "arms": {"B": {"score": 32, "pass": true}, "C": {"score": 32, "pass": true}}, "scores": {"A1": 32, "A2": 32, "B": 32, "C": 32}}
- G4: {"B": {"per_run": {"B1": {"investigate": false, "note": "acceptance 0.7746 vs expectation 0.53 (in band [0.265, 1.06])"}, "B2": {"investigate": false, "note": "acceptance 0.8116 vs expectation 0.53 (in band [0.265, 1.06])"}, "B3": {"investigate": false, "note": "acceptance 0.8788 vs expectation 0.53 (in band [0.265, 1.06])"}}, "investigate": false}, "C": {"per_run": {"C1": {"investigate": false, "note": "acceptance 0.6364 vs expectation 0.83 (in band [0.415, 1.66])"}, "C2": {"investigate": false, "note": "acceptance 0.6364 vs expectation 0.83 (in band [0.415, 1.66])"}, "C3": {"investigate": fa

Rollback state: production restored + hash-verified; final state = shipped arm (verified)
