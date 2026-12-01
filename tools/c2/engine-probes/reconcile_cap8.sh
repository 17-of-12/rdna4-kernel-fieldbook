#!/bin/bash
# reconcile.sh — idempotent production reconciliation for the cap8 window,
# [gpu-host]. Run it after ANY abnormal end of run_cap_window.sh (SIGKILL, ssh
# drop, OOM): if the current drop-in is the ARM doc, restore the production
# drop-in from the window backup and verify; if it already is production
# (byte-identical to the backup), do nothing.
set -u
DIR=[user-home]/cap8
SV=[user-home]/c2/serve-variant.sh
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BACKUP=$DIR/backup/10-variant.conf
EXPECTED_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
sha() { sha256sum "$1" | cut -d' ' -f1; }
[ -f "$BACKUP" ] || { echo "reconcile: NO_BACKUP ($BACKUP)"; exit 1; }
cur=$(sha "$DROPIN")
bak=$(sha "$BACKUP")
if [ "$cur" = "$bak" ]; then
  svc=$(systemctl is-active loom-serve-gfx12 2>/dev/null || echo unknown)
  echo "reconcile: drop-in already production (sha $cur); service=$svc program_sha=$(sha $PROG)"
  [ "$svc" = "active" ] && [ "$(sha $PROG)" = "$EXPECTED_SHA" ] \
    || echo "reconcile: WARNING — drop-in is production but service/sha not verified"
  exit 0
fi
echo "reconcile: current drop-in sha $cur != backup $bak"
if echo "$(cat "$DROPIN")" | grep -q "deploy-cap8.json"; then
  echo "reconcile: current drop-in IS THE ARM — restoring production"
  timeout 1500 bash "$SV" restore --from "$BACKUP" 2>&1 | sed 's/^/restore: /'
  rc=$?
  svc=$(systemctl is-active loom-serve-gfx12 2>/dev/null || echo unknown)
  echo "reconcile: service=$svc program_sha=$(sha $PROG) dropin_sha=$(sha $DROPIN)"
  [ $rc -eq 0 ] && [ "$svc" = "active" ] && [ "$(sha $PROG)" = "$EXPECTED_SHA" ] \
    && [ "$(sha $DROPIN)" = "$bak" ] \
    && echo "reconcile: production verified" || echo "reconcile: FAILED — investigate"
else
  echo "reconcile: UNRECOGNIZED drop-in (not the arm, not the backup) — NOT touching it"
  exit 1
fi
