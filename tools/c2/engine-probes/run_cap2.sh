#!/bin/bash
# run_cap2.sh — capacity-2 arm of probe 1c: run the probe against the
# RESTORED PRODUCTION service (automatic prefix capacity = 2). No config
# change at all: the EXIT trap only verifies the service is still active
# with the expected program sha (nothing was ever stopped, so there is
# nothing to restore — same construction as run_probe1b.sh).
set -u
DIR=[user-home]/cap8
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
EXPECTED_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
sha() { sha256sum "$1" | cut -d' ' -f1; }
SALT=${1:?usage: run_cap2.sh <salt>}
log() { echo "[cap2 $(date -u +%H:%M:%SZ)] $*"; }
report_state() {
  local svc psha
  svc=$(systemctl is-active loom-serve-gfx12 2>/dev/null || echo unknown)
  psha=$(sha "$PROG")
  log "trap: service=$svc program_sha=$psha dropin_sha=$(sha "$DROPIN")"
  [ "$svc" = "active" ] || echo "TRAP-ALERT: loom-serve-gfx12 is NOT active at probe end"
  [ "$psha" = "$EXPECTED_SHA" ] || echo "TRAP-ALERT: deployed program sha changed"
}
trap report_state EXIT INT TERM
log "pre: service=$(systemctl is-active loom-serve-gfx12) program_sha=$(sha "$PROG") dropin_sha=$(sha "$DROPIN")"
exec 9>/var/lock/loom-bench.lock
if ! flock -n 9; then log "LOCK_HELD"; exit 3; fi
timeout 3000 python3 "$DIR/probe_prefix_reuse_cap.py" \
  --base http://127.0.0.1:8402 --salt "$SALT" --no-lock \
  --out "$DIR/runs/probe1c-cap2-$SALT.json" 2>&1 | sed 's/^/probe: /'
rc=$?
log "wrapper rc=$rc"
exit $rc
