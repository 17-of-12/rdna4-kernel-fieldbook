#!/bin/bash
# run_cap_window.sh — the capacity-2-vs-8 window driver (probe 1c), [gpu-host].
#
#   deploy cap8 arm (scratch deploy doc, production program + model.json
#       UNCHANGED) -> verify the arm's effective capacity from telemetry ->
#       run probe 1c -> restore production from the backup, on EVERY exit
#       path (success, failure, SIGTERM/SIGINT/SIGHUP) via the EXIT trap.
#
# The trap is proven by the kill test: launch with --kill-test, kill it with
# SIGTERM after the arm is up; the trap must restore production and verify
# active + program sha. (SIGKILL cannot be trapped by any process; if this
# driver is SIGKILLed, run reconcile.sh — it is idempotent.)
#
# Nothing in [deploy-root] is written. The scratch "package" is a copy of the
# deployed program (for serve-variant's sha provenance check only); the arm
# runs the production program file under the scratch deploy doc, which
# differs from production by exactly one definition field:
#   "prefix_cache_capacity": 8
# (the explicit path bypasses the automatic iree_min(2, ...) cap,
#  cache_policy.c / configuration.c:449).

set -u
DIR=[user-home]/cap8
SV=[user-home]/c2/serve-variant.sh
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BACKUP_DIR=$DIR/backup
PKG=$DIR/pkg
ARM_DOC=$DIR/deploy-cap8.json
EXPECTED_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
ARM_CAPACITY=8

sha() { sha256sum "$1" | cut -d' ' -f1; }
log() { echo "[cap-window $(date -u +%H:%M:%SZ)] $*"; }

SALT=""
KILL_TEST=0
for a in "$@"; do
  case "$a" in
    --kill-test) KILL_TEST=1 ;;
    *) SALT=$a ;;
  esac
done
[ -n "$SALT" ] || { echo "usage: run_cap_window.sh <salt> [--kill-test]"; exit 2; }

RESTORED=0
restore_and_verify() {
  [ "$RESTORED" = "1" ] && return 0
  RESTORED=1
  log "TRAP: restoring production (backup $BACKUP_DIR/10-variant.conf)"
  timeout 1500 bash "$SV" restore --from "$BACKUP_DIR/10-variant.conf" 2>&1 \
    | sed 's/^/restore: /'
  local rc=$?
  local svc psha
  svc=$(systemctl is-active loom-serve-gfx12 2>/dev/null || echo unknown)
  psha=$(sha "$PROG")
  log "trap: service=$svc program_sha=$psha"
  if [ "$svc" != "active" ] || [ "$psha" != "$EXPECTED_SHA" ]; then
    echo "TRAP-ALERT: production NOT verified after restore (service=$svc sha=$psha)"
  else
    log "trap: production verified (active + sha $psha)"
  fi
  return $rc
}
trap restore_and_verify EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# 0. clock state + lock
log "host=$(hostname) clock=$(date -u) uptime=$(uptime -p 2>/dev/null || uptime)"
log "service started: $(systemctl show loom-serve-gfx12 -p ExecMainStartTimestamp --value 2>/dev/null)"
exec 9>/var/lock/loom-bench.lock
if ! flock -n 9; then log "LOCK_HELD: another window owns the GPU lock"; exit 3; fi

# 1. baseline: production active with the expected program
svc=$(systemctl is-active loom-serve-gfx12 2>/dev/null || echo unknown)
sha0=$(sha "$PROG")
log "baseline: service=$svc program_sha=$sha0 dropin_sha=$(sha "$DROPIN")"
[ "$svc" = "active" ] || { log "BASELINE_NOT_ACTIVE"; exit 4; }
[ "$sha0" = "$EXPECTED_SHA" ] || { log "BASELINE_SHA_MISMATCH"; exit 4; }

# 2. backup the current (production) drop-in. Idempotent: a backup that is
#    byte-identical to the current drop-in is provenance from an earlier
#    pass of THIS window (the kill test) and is reused, not refetched.
mkdir -p "$BACKUP_DIR"
if [ -f "$BACKUP_DIR/10-variant.conf" ] && \
   [ "$(sha "$BACKUP_DIR/10-variant.conf")" = "$(sha "$DROPIN")" ]; then
  log "backup: reusing byte-identical backup sha=$(sha "$BACKUP_DIR/10-variant.conf")"
else
  timeout 60 bash "$SV" backup "$BACKUP_DIR" 2>&1 | sed 's/^/backup: /' \
    || { log "BACKUP_FAILED"; exit 5; }
fi
[ -f "$BACKUP_DIR/10-variant.conf.sha256" ] || { log "BACKUP_SIDECAR_MISSING"; exit 5; }

# 3. scratch package: a copy of the deployed program (serve-variant reads it
#    for the sha provenance check; the arm runs the production file).
mkdir -p "$PKG/program"
cp -f "$PROG" "$PKG/program/llm.loom"
[ "$(sha "$PKG/program/llm.loom")" = "$EXPECTED_SHA" ] \
  || { log "PKG_COPY_SHA_MISMATCH"; exit 5; }
[ -f "$ARM_DOC" ] || { log "NO_ARM_DOC: $ARM_DOC"; exit 5; }
armcap=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["definition"]["prefix_cache_capacity"])' "$ARM_DOC")
[ "$armcap" = "$ARM_CAPACITY" ] || { log "ARM_DOC_WRONG_CAPACITY: $armcap"; exit 5; }

# 4. deploy the arm (restarts the unit; verifies program sha + completion)
log "deploying arm: doc=$ARM_DOC (prefix_cache_capacity=$ARM_CAPACITY)"
timeout 1800 bash "$SV" deploy "$PKG" --doc "$ARM_DOC" 2>&1 | sed 's/^/deploy: /'
rc=$?
[ $rc -eq 0 ] || { log "DEPLOY_FAILED rc=$rc"; exit 6; }

# 5. verify the arm's EFFECTIVE capacity from the service's own telemetry
log "verifying effective prefix capacity (expect $ARM_CAPACITY)"
# The fresh service's ring replay starts at process start, and the first
# text_memory heartbeats fire BEFORE the model is registered (capacity 0).
# So: sample the LIVE event past the ring head (sequence > head from the
# stream identity event) and retry until it actually says $ARM_CAPACITY.
cap=""
for _ in $(seq 1 30); do
  cap=$(timeout 25 python3 - <<'EOF'
import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:8402/logz/stream",
                             headers={"X-Loom-Model": "inkling-fp8-4x192k"})
head = None
last = None
with urllib.request.urlopen(req, timeout=15) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        try:
            ev = json.loads(line[5:].strip())
        except Exception:
            continue
        if ev.get("event") == "stream" and head is None:
            head = ev.get("head")
        elif ev.get("event") == "text_memory":
            last = ev
            if head is not None and ev.get("sequence", 0) > head:
                break   # first live event: fresh
if last is not None:
    pc = (last.get("prefix_cache") or {}).get("capacity")
    print("" if pc is None else pc)
EOF
)
  [ "$cap" = "$ARM_CAPACITY" ] && break
  sleep 4
done
[ "$cap" = "$ARM_CAPACITY" ] || { log "ARM_CAPACITY_NOT_EFFECTIVE: saw $cap"; exit 7; }
log "arm effective: prefix_cache.capacity=$cap"

# 6. run the probe (records raw usage + telemetry series + verdict)
log "running probe 1c (salt $SALT)"
if [ "$KILL_TEST" = "1" ]; then
  log "KILL-TEST: arm is up and verified; idling 300 s for the operator to"
  log "KILL-TEST: send SIGTERM; the EXIT trap must restore production."
  sleep 300
  log "KILL-TEST: idle finished without a signal (test inconclusive)"
else
  timeout 3000 python3 "$DIR/probe_prefix_reuse_cap.py" \
    --base http://127.0.0.1:8402 --salt "$SALT" --no-lock \
    --arm-doc "$ARM_DOC" \
    --out "$DIR/runs/probe1c-cap${ARM_CAPACITY}-${SALT}.json" 2>&1 \
    | sed 's/^/probe: /'
  rc=$?
  [ $rc -eq 0 ] || log "PROBE_FAILED rc=$rc"
fi
log "window done; trap restores production now"
exit 0
