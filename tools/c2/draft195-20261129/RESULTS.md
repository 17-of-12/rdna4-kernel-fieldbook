# draft195 window results (2026-11-29)

- started: 2026-11-30T08:34:12Z  finished: 2026-11-30T10:09:08Z  duration: 1.582 h
- verdict: **REJECTED**
- restore verified: True

| run | aggregate tok/s | acceptance | wall s |
|---|---|---|---|
| A1 | 67.81 | None | 97.6 |
| A2 | 68.18 | None | 97.5 |
| A3 | 67.69 | None | 97.5 |
| A4 | 66.96 | None | 97.6 |
| B1 | 87.01 | 0.75 | 96.1 |
| B2 | 92.66 | 0.8235 | 95.9 |
| B3 | 86.91 | 0.7222 | 96.1 |
| C1 | 97.77 | 0.6161 | 95.8 |
| C2 | 99.73 | 0.6161 | 95.7 |
| C3 | 103.75 | 0.6792 | 95.7 |


## Named deviations (recorded, not amended)

- **G1_INCARNATION_PER_PROCESS** — rules.json pre-registers 'B/C: loom.incarnation exactly +1'; measured on the card 2026-11-29 loom.incarnation is a per-process counter (two distinct processes both report 1), so +1 is impossible across a restart. Enforced instead: ExecMainPID must CHANGE across a B/C deploy (and be unchanged for A), plus the unchanged registration/phase/admission checks; for B/C the in-band draft-charge delta independently proves the new config materialised.
- **G1_DRAFT_CHARGE_CHANNEL** — rules.json pre-registers the draft charge as a parameters.* byte delta in [1.425, 2.156] GiB; measured run 6 + diag: parameters.* carries only parameter tensors (B-A = 0.3635 GiB reserved = drafter weights, all phases) and the 1.50 GiB draft region appears in no byte channel — its registration trace is the pool_capacity carve-out (1,835,008 -> 1,468,000 token slots, measured) and its in-flight operation the draft walk (93.4 vs 67.2 tok/s, measured). Charge measured as drafter-weight component (parameters.*.reserved delta) + pre-registered region geometry (1.50 GiB) against the unchanged band.
- **G3_HOLDOUT_REQUEST_FIX** — Run 7's G3_MISCALIBRATED void (A1 0/32) was a runner defect, not a set miscalibration: the holdout worker used raw urlopen(url, bytes) — no Content-Type header — and the service rejected every request with 415 (measured: all 32/32 problems x all 4 arms, including production). Fixed to the proven c4_ladder.py Request+Content-Type pattern (A/B tested on the card: 415 without, 200 with). max_tokens raised 32 -> 512 (unpinned by the pre-registered shape; the production model is a reasoning model — measured 41 tokens for '7*8', content empty at 32, '56' at 256). No pre-registered rule changed: set, shape, scoring, floor, pass_per_arm and miscalibration are all as written.
- **G4_METRICS_SCHEMA2** — Measured on the card 2026-11-30 (diagB 001-046): a draft-enabled incarnation's observation payload flips from schema 1 (idle: full field set incl. draft_proposed_tokens) to schema 2 (in-flight AND post-run: draft_proposed_tokens omitted, draft_accepted_inputs retained and incrementing) and does not revert until the next incarnation; the no-drafter production incarnation always reports schema 1 with both counters (0). The pre-registered G4 acceptance ratio (draft_accepted_inputs / draft_proposed_tokens from /metrics deltas) is therefore unmeasurable on the draft arms while the engine drops the counter. G4 is pre-registered as recorded, not a pass/fail gate (outside-band => investigation); the G5 decision is tok/s-based (median pair ratio vs 1+MDE) and consumes no acceptance. g1_metrics (presence) is adapted to the measured states: accepted in before+after, proposed in before (idle). The engine reporting defect is filed as an investigation after the run. No pre-registered gate threshold changed. ROOT CAUSE FOUND + FIXED (concurrent fix, 2026-11-30 ~07:45Z, [user-home][user-home]/draft195/fix-proposal-counts/README.md): the deployed program's 13-arg @publish_epoch makes the engine's model.c read proposal_count = UINT32_MAX for every verified span -> telemetry marks proposal_counts_known=false -> statistics.c emits legacy topic v2 (schema 2) permanently. Program-side fix: 14-arg publish_epoch (control.loom writes per-span proposal counts; service.loom decl + wrappers), lint/compile-validated, live-smoke-validated on 8406 with draft_depth 1. Deployed to [deploy-root]/Inkling-2-Mini-fp8kv/program/ (control sha ebe653e0ea884177987f…, service sha a390abcfc00a5cd0a296…) — the production base package; the next production restart loads it (verify at restore). Run 9's C-seq void was this fix mid-deploy colliding with the capture window (their control deploy dropped the seq-package @prepare_request definition); kl-patch-seq rebuilds the definition and the rebuilt caps service sha b1c75c8e73e247da matches their README byte-for-byte. Draft arms therefore run the fixed program and G4 acceptance IS measurable this run (g4_acceptance records the ratio vs the expectation band; schema-2 fallback path retained).
- G2: {"floor": 0.0, "arms": {"B": 0.0, "C": 0.0}, "code": "G2_PASS", "ok": true, "degraded": true, "detail": "all comparisons bit-identical [degraded: capture docs ran without draft_depth]"}
- G3: {"ok": true, "code": "G3_PASS", "a1_score": 32, "arms": {"B": {"score": 32, "pass": true}, "C": {"score": 32, "pass": true}}, "scores": {"A1": 32, "A2": 32, "B": 32, "C": 32}}
- G4: {"B": {"per_run": {"B1": {"investigate": false, "note": "acceptance 0.75 vs expectation 0.53 (in band [0.265, 1.06])"}, "B2": {"investigate": false, "note": "acceptance 0.8235 vs expectation 0.53 (in band [0.265, 1.06])"}, "B3": {"investigate": false, "note": "acceptance 0.7222 vs expectation 0.53 (in band [0.265, 1.06])"}}, "investigate": false}, "C": {"per_run": {"C1": {"investigate": false, "note": "acceptance 0.6161 vs expectation 0.83 (in band [0.415, 1.66])"}, "C2": {"investigate": false, "note": "acceptance 0.6161 vs expectation 0.83 (in band [0.415, 1.66])"}, "C3": {"investigate": fals
- G5: {"se": 0.292809488510015, "mde": 0.58561897702003, "b_median": 1.2839414980056139, "c_median": 1.4627456732179525, "b_pass": false, "c_pass": false, "adopt": null, "b_ratios": [1.2831440790443889, 1.359049574655324, 1.2839414980056139], "c_ratios": [1.4418227400088481, 1.4627456732179525, 1.532722706455902]}

Rollback state: production restored + hash-verified (final state = production)
