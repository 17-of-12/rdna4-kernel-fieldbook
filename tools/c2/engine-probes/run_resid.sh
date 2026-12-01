#!/usr/bin/env bash
# Residency-regression window runner v2 (2026-11-29, [gpu-host], GPU 1 only).
#
# Ladder (all invocations bounded; each round is the deployfail-20261127 /
# 4x124k incident shape: 4 concurrent sessions, 64 decode tokens, fresh salt):
#   0. preflight: program sha, lock, service state
#   1. restart loom-serve-gfx12, wait for ready (bounded)
#   2. smoke (small request)
#   3. rounds 1-2 @ 60k (the incident: 2nd consecutive 4-session run died)
#   4. rounds 3-4 @ 60k (cumulative fill)          [only if still healthy]
#   5. round 1 @ 84k (incident depth)              [only if still healthy]
#   6. round 1 @ 124k (window shape)               [only if still healthy]
#   7. abort: one 60k request aborted mid-prefill, then 4k probe
#   8. retry: poll 4k probe for up to 10 min (idle-release question)
#
# After every stage a 4k probe records whether new residency is still
# admissible; the first failing probe marks the tipping point.
# Exit trap: if the service is not active on any exit, restart it and wait
# for ready again.
set -u
OUT=${OUT:-[user-home]/resid}
RUN=$OUT/run2-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RUN"
LOG=$RUN/run.log
PROBE=[user-home]/resid/resid_probe.py
LOCK=/var/lock/loom-bench.lock
BASE=http://127.0.0.1:8402
EXPECT_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }

restore_service() {
  if sudo -n systemctl is-active -q loom-serve-gfx12; then return 0; fi
  log "trap: service not active; restarting"
  sudo -n systemctl restart loom-serve-gfx12 || return 1
  wait_ready 180 || log "trap: service failed to become ready"
}
on_exit() {
  rc=$?
  restore_service || log "trap: restore FAILED - service left stopped"
  log "trap: exit rc=$rc service=$(sudo -n systemctl is-active loom-serve-gfx12)"
}
trap on_exit EXIT

wait_ready() {
  local max=${1:-240} i=0
  while [ "$i" -lt "$max" ]; do
    if curl -s -m 5 "$BASE/v1/models" 2>/dev/null | grep -q '"id"'; then
      log "ready after ${i}s"; return 0
    fi
    sleep 2; i=$((i + 2))
  done
  return 1
}

# True (0) if the latest 4k probe in the most recent stage dir returned 200.
healthy() {
  local d=$1
  [ -f "$d/record.jsonl" ] || return 1
  python3 - "$d/record.jsonl" <<'EOF'
import json, sys
last = None
for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("{"):
        continue
    ev = json.loads(line)
    if ev.get("kind") in ("4k-probe",) or str(ev.get("kind", "")).startswith("probe-"):
        last = ev
sys.exit(0 if last and last.get("http_code") == 200 else 1)
EOF
}

stage() {  # stage <name> <timeout> -- probe args...
  local name=$1 timeout=$2; shift 2
  log "stage $name: probe $*"
  timeout "$timeout" python3 "$PROBE" --out "$RUN/$name" "$@" \
    || log "stage $name exited non-zero (recorded)"
  if healthy "$RUN/$name"; then
    log "stage $name: HEALTHY (last probe 200)"
    return 0
  fi
  log "stage $name: STUCK (last probe non-200 or missing)"
  return 1
}

# ---- preflight
sudo -n true || die "no passwordless sudo"
sha=$(sha256sum [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom | cut -d' ' -f1)
[ "$sha" = "$EXPECT_SHA" ] || die "program sha mismatch: $sha"
log "preflight: program sha OK"
if [ -e "$LOCK" ]; then
  lockpid=$(cat "$LOCK" 2>/dev/null)
  if [ -n "${lockpid:-}" ] && kill -0 "$lockpid" 2>/dev/null; then
    die "gpu lock held by pid $lockpid"
  fi
  rm -f "$LOCK"
fi
echo $$ > "$LOCK"
log "preflight: lock taken (pid $$)"

# ---- 1. fresh restart
log "restart loom-serve-gfx12"
sudo -n systemctl restart loom-serve-gfx12 || die "restart failed"
wait_ready 240 || die "service did not become ready in 240s"
timeout 60 python3 "$PROBE" --mode status --out "$RUN/pre" || die "pre-status failed"

# ---- 2. smoke (record only; not a health gate)
log "stage smoke: probe --mode smoke"
timeout 300 python3 "$PROBE" --mode smoke --out "$RUN/smoke" \
  || log "smoke exited non-zero (recorded)"

# ---- 3-6. escalation ladder (stop at the first stuck stage except abort/retry)
STUCK=no
stage rounds-1-2-60k 2400 --mode runs --depth 61440 --rounds 2 --concurrent 4 \
  || STUCK=yes
if [ "$STUCK" = no ]; then
  stage rounds-3-4-60k 2400 --mode runs --depth 61440 --rounds 2 --concurrent 4 \
    || STUCK=yes
fi
if [ "$STUCK" = no ]; then
  stage round-84k 2400 --mode runs --depth 84000 --rounds 1 --concurrent 4 \
    || STUCK=yes
fi
if [ "$STUCK" = no ]; then
  stage round-124k 2700 --mode runs --depth 124000 --rounds 1 --concurrent 4 \
    || STUCK=yes
fi

# ---- 7. abort (client abort mid-prefill; also a 503 marker if already stuck)
stage abort 900 --mode abort --abort-after-s 4

# ---- 8. retry (idle-release question: poll 4k for up to 10 min)
stage retry 720 --mode retry --poll-s 30 --poll-max-s 600

# ---- final state
timeout 60 python3 "$PROBE" --mode status --out "$RUN/post" || die "post-status failed"
log "done: $RUN (stuck_after=$STUCK)"
