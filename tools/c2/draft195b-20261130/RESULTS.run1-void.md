# draft195b window results (2026-11-30) — corrected G5

- started: 2026-11-30T10:57:36Z  finished: 2026-11-30T10:59:38Z  duration: 0.034 h
- verdict: **VOID** — G2_KLARM_FAIL: G2_KLARM_FAIL: rc=1 in timeout 1800 bash [user-home][user-home]/draft195b/tools/kl_window.sh deploy [user-home][user-home]/draft195b/caps/A-seq [user-home]/…: Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import json,sys; print(json.load(open(sys.argv[1]))['model']['path'])
                                     ~~~~^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '[user-home][user-home]/draft195b/caps/doc-A.json'
 
- restore verified: True

## Prior record (run 10 — expectation ONLY, never the decision data)

- source: tools/c2[user-home]/draft195-20261129/RESULTS.json (run 10), pinned sha 736768481fe4b9b0…; verdict: REJECTED
- ladder tok/s: {"A1": 67.81, "A2": 68.18, "A3": 67.69, "A4": 66.96, "B1": 87.01, "B2": 92.66, "B3": 86.91, "C1": 97.77, "C2": 99.73, "C3": 103.75}
- paired ratios: {"B": [1.2831, 1.359, 1.2839], "C": [1.4418, 1.4627, 1.5327]}
- medians: B 1.2839 / C 1.4627; acceptance: {"B": {"B1": 0.75, "B2": 0.8235, "B3": 0.7222}, "C": {"C1": 0.6161, "C2": 0.6161, "C3": 0.6792}}

## Package-state watcher (NEW, draft195b)

- checks: window-start
- window-start shas (== pre-registered pins): control.loom ebe653e0ea88…; llm.loom 113c95b7adad…; prepare.loom 3a111c8a5efd…; service.loom a390abcfc00a…; storage.loom 5133094f7abd…


## Named deviations (recorded, not amended — carried from draft195 run 10)

- **G1_INCARNATION_PER_PROCESS** — rules.json pre-registers 'B/C: loom.incarnation exactly +1'; measured on the card 2026-11-29 loom.incarnation is a per-process counter (two distinct processes both report 1), so +1 is impossible across a restart. Enforced instead: ExecMainPID must CHANGE across a B/C deploy (and be unchanged for A), plus the unchanged registration/phase/admission checks; for B/C the in-band draft-charge delta independently proves the new config materialised.
- **G1_DRAFT_CHARGE_CHANNEL** — rules.json pre-registers the draft charge as a parameters.* byte delta in [1.425, 2.156] GiB; measured run 6 + diag: parameters.* carries only parameter tensors (B-A = 0.3635 GiB reserved = drafter weights, all phases) and the 1.50 GiB draft region appears in no byte channel — its registration trace is the pool_capacity carve-out (1,835,008 -> 1,468,000 token slots, measured) and its in-flight operation the draft walk (93.4 vs 67.2 tok/s, measured). Charge measured as drafter-weight component (parameters.*.reserved delta) + pre-registered region geometry (1.50 GiB) against the unchanged band.
- **G3_HOLDOUT_REQUEST_FIX** — Run 7's G3_MISCALIBRATED void (A1 0/32) was a runner defect, not a set miscalibration: the holdout worker used raw urlopen(url, bytes) — no Content-Type header — and the service rejected every request with 415 (measured: all 32/32 problems x all 4 arms, including production). Fixed to the proven c4_ladder.py Request+Content-Type pattern (A/B tested on the card: 415 without, 200 with). max_tokens raised 32 -> 512 (unpinned by the pre-registered shape; the production model is a reasoning model — measured 41 tokens for '7*8', content empty at 32, '56' at 256). No pre-registered rule changed: set, shape, scoring, floor, pass_per_arm and miscalibration are all as written.
- **G4_METRICS_SCHEMA2** — Measured on the card 2026-11-30 (diagB 001-046): a draft-enabled incarnation's observation payload flips from schema 1 (idle: full field set incl. draft_proposed_tokens) to schema 2 (in-flight AND post-run: draft_proposed_tokens omitted, draft_accepted_inputs retained and incrementing) and does not revert until the next incarnation; the no-drafter production incarnation always reports schema 1 with both counters (0). The pre-registered G4 acceptance ratio (draft_accepted_inputs / draft_proposed_tokens from /metrics deltas) is therefore unmeasurable on the draft arms while the engine drops the counter. G4 is pre-registered as recorded, not a pass/fail gate (outside-band => investigation); the G5 decision is tok/s-based (median pair ratio vs 1+MDE) and consumes no acceptance. g1_metrics (presence) is adapted to the measured states: accepted in before+after, proposed in before (idle). The engine reporting defect is filed as an investigation after the run. No pre-registered gate threshold changed. ROOT CAUSE FOUND + FIXED (concurrent fix, 2026-11-30 ~07:45Z, [user-home][user-home]/draft195/fix-proposal-counts/README.md): the deployed program's 13-arg @publish_epoch makes the engine's model.c read proposal_count = UINT32_MAX for every verified span -> telemetry marks proposal_counts_known=false -> statistics.c emits legacy topic v2 (schema 2) permanently. Program-side fix: 14-arg publish_epoch (control.loom writes per-span proposal counts; service.loom decl + wrappers), lint/compile-validated, live-smoke-validated on 8406 with draft_depth 1. Deployed to [deploy-root]/Inkling-2-Mini-fp8kv/program/ (control sha ebe653e0ea884177987f…, service sha a390abcfc00a5cd0a296…) — the production base package; the next production restart loads it (verify at restore). Run 9's C-seq void was this fix mid-deploy colliding with the capture window (their control deploy dropped the seq-package @prepare_request definition); kl-patch-seq rebuilds the definition and the rebuilt caps service sha b1c75c8e73e247da matches their README byte-for-byte. Draft arms therefore run the fixed program and G4 acceptance IS measurable this run (g4_acceptance records the ratio vs the expectation band; schema-2 fallback path retained).

## Void reason

G2_KLARM_FAIL: G2_KLARM_FAIL: rc=1 in timeout 1800 bash [user-home][user-home]/draft195b/tools/kl_window.sh deploy [user-home][user-home]/draft195b/caps/A-seq [user-home]/…: Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import json,sys; print(json.load(open(sys.argv[1]))['model']['path'])
                                     ~~~~^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '[user-home][user-home]/draft195b/caps/doc-A.json'
 

Rollback state: production restored + hash-verified (final state = production)
