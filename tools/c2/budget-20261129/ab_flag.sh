#!/usr/bin/env bash
# 2026-11-29 A/B: does the idle-trim flag change what one deep 124k row costs?
# Phase A: 29gib + --workspace_idle_ms=15000   Phase B: 28gib, no idle flag
# Each phase: restart, idle, full status, one 1x124k session, full status.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/abflag-$TS
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BASE=http://127.0.0.1:8402
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
trap 'log "trap exit rc=$?"' EXIT

full() { # full <label> : full status dump (pool retained + workspace + storage + params)
  curl -s -m 25 "$BASE/v1/status" > "$W/full-$1.json"
  python3 - "$W/full-$1.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); g=lambda b:(b or 0)/2**30
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
mem=p.get("memory") or {}; r=mem.get("retained") or {}
print("FULL %-6s reg=%-6s retained=%.2f cached=%.2f peak=%.2f ws=%.2f storage=%.2f params=%.2f limit=%.2f idle=%s" % (
  sys.argv[2], m.get("registration"), g(r.get("committed_bytes")), g(r.get("cached_bytes")),
  g(r.get("peak_bytes")), g((mem.get("workspace") or {}).get("committed_bytes")),
  g((mem.get("storage") or {}).get("committed_bytes")),
  g(((m.get("parameters") or {}).get("primary") or {}).get("committed_bytes")),
  g(r.get("limit_bytes")), p.get("idle")))
EOF
}
wait_ready() {
  local i=0
  while [ $i -lt 60 ]; do
    if curl -s -m 15 "$BASE/v1/status" | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
m=(d.get("data") or [{}])[0].get("loom",{})
sys.exit(0 if m.get("registration")=="ready" else 1)'; then log "ready ~$((i*10))s"; return 0; fi
    i=$((i+1)); sleep 10
  done
  log "TIMEOUT"; return 1
}
phase() { # phase <label> <mem> <idleflag yes|no>
  local lbl=$1 mem=$2 idle=$3
  log "=== phase $lbl mem=$mem idle_flag=$idle"
  if [ "$idle" = yes ]; then FLAGS="--workspace_idle_ms=15000"; else FLAGS=""; fi
  cat > "$W/dropin-$lbl.conf" <<EOF
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a --pool_backing=elastic --memory_bytes=$mem $FLAGS --listen=0.0.0.0:8402 --model=[deploy-root]/deploy-fp8-4x192k-big.json
Restart=on-failure
RestartSec=10
EOF
  sudo -n cp "$W/dropin-$lbl.conf" "$DROPIN"
  sudo -n systemctl daemon-reload
  sudo -n systemctl restart loom-serve-gfx12
  wait_ready || return 1
  sleep 25
  full "$lbl-idle"
  timeout 900 python3 "$B/c4_ladder.py" "$lbl-1x124k" 184000 64 "$W/$lbl.json" --nsess 1 > "$W/$lbl.stdout" 2>&1
  log "run rc=$?"
  full "$lbl-after"
  grep -E '^  +[0-9]|aggregate decode' "$W/$lbl.stdout" | head -4
  return 0
}
log "ab window $W"
phase A 29gib yes
sleep 20; full A-trimmed
phase B 28gib no
sleep 20; full B-trimmed
# leave phase A's drop-in (the intended production config) installed and running
sudo -n cp "$W/dropin-A.conf" "$DROPIN"; sudo -n systemctl daemon-reload
sudo -n systemctl restart loom-serve-gfx12
wait_ready || log "WARN: not ready after restore"
full restored
log "done"