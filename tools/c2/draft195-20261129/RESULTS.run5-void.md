# draft195 window results (2026-11-29)

- started: 2026-11-30T01:23:32Z  finished: 2026-11-30T02:08:25Z  duration: 0.748 h
- verdict: **VOID** — CARD_ACTION: CARD_ACTION: rc=1 in timeout 1800 bash [user-home][user-home]/draft195/tools/serve-variant.sh deploy [deploy-root]/Inkling-2-Mini-fp8kv --doc /home/austi…: [serve-variant] REFUSING: NO_DEPLOY_DOC — [user-home][user-home]/draft195/arm-docs/deploy-fp8-4x192k-big.draftB.json does not exist
 [serve-variant] resolved drop-in dir (existing): /etc/systemd/system/loom-serve-gfx12.service.d

- restore verified: True

- G2: {"floor": 0.0, "arms": {"B": 0.0, "C": 0.0}, "code": "G2_PASS", "ok": true, "degraded": true, "detail": "all comparisons bit-identical [degraded: capture docs ran without draft_depth]"}

## Void reason

CARD_ACTION: CARD_ACTION: rc=1 in timeout 1800 bash [user-home][user-home]/draft195/tools/serve-variant.sh deploy [deploy-root]/Inkling-2-Mini-fp8kv --doc /home/austi…: [serve-variant] REFUSING: NO_DEPLOY_DOC — [user-home][user-home]/draft195/arm-docs/deploy-fp8-4x192k-big.draftB.json does not exist
 [serve-variant] resolved drop-in dir (existing): /etc/systemd/system/loom-serve-gfx12.service.d


Rollback state: production restored + hash-verified (final state = production)
