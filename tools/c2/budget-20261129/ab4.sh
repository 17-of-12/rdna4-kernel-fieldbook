#!/usr/bin/env bash
# 2026-11-29 decisive A/B: 4x124k on the PRE-CHANGE config (28gib, no idle flag,
# = what production actually ran when the ledger recorded 124.78/124.31 tok/s)
# vs the NEW config (29gib + --workspace_idle_ms=15000).
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/ab4-$TS
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
BASE=http://127.0.0.1:8402
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
trap 'log "trap exit rc=$?"' EXIT

full() {
  curl -s -m 25 "$BASE/v1/status" > "$W/full-$1.json"
  python3 - "$W/full-$1.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); g=lambda b:(b or 0)/2**30
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
mem=p.get("memory") or {}; r=mem.get("retained") or {}
print("FULL %-10s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f ws=%5.2f storage=%.2f params=%5.2f limit=%5.2f" % (
  sys.argv[2], m.get("registration"), g(r.get("committed_bytes")), g(r.get("cached_bytes")),
  g(r.get("peak_bytes")), g((mem.get("workspace") or {}).get("committed_bytes")),
  g((mem.get("storage") or {}).get("committed_bytes")),
  g(((m.get("parameters") or {}).get("primary") or {}).get("committed_bytes")),
  g(r.get("limit_bytes"))))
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
phase() { # phase <label> <mem> <flags>
  local lbl=$1 mem=$2 flags=$3
  log "=== phase $lbl: mem=$mem flags='$flags'"
  cat > "$W/dropin-$lbl.conf" <<EOF
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a --pool_backing=elastic --memory_bytes=$mem $flags --listen=0.0.0.0:8402 --model=[deploy-root]/deploy-fp8-4x192k-big.json
Restart=on-failure
RestartSec=10
EOF
  sudo -n cp "$W/dropin-$lbl.conf" "$DROPIN"; sudo -n systemctl daemon-reload
  sudo -n systemctl restart loom-serve-gfx12
  wait_ready || return 1
  sleep 25
  full "$lbl-idle"
  local t0=$SECONDS
  timeout 900 python3 "$B/c4_ladder.py" "$lbl" 184000 64 "$W/$lbl.json" > "$W/$lbl.stdout" 2>&1
  log "run rc=$? elapsed=$((SECONDS-t0))s"
  grep -E '^  +[0-9]|aggregate decode|REFUSING' "$W/$lbl.stdout" | head -8
  full "$lbl-after"
  local i=0
  while [ $i -lt 6 ]; do
    sleep 20; i=$((i+1))
    full "$lbl-t$((i*20))"
    python3 - "$W/full-$lbl-t$((i*20)).json" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); m=(d.get("data") or [{}])[0].get("loom",{})
print("  reg=%s at t=%ss" % (m.get("registration"), sys.argv[1].split("-t")[-1].split(".json")[0]))
EOF
    case "$(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print((d.get("data") or [{}])[0].get("loom",{}).get("registration"))' "$W/full-$lbl-t$((i*20)).json")" in
      ready) log "recovered after ~$((i*20))s idle"; break;;
    esac
  done
  return 0
}
log "ab4 window $W"
phase N 28gib ""
[ -f "$W/N.json" ] && log "PHASE N produced a summary" || log "PHASE N produced NO summary"
phase T 29gib "--workspace_idle_ms=15000"
# leave phase T (the intended production config) installed and running
sudo -n cp "$W/dropin-T.conf" "$DROPIN"; sudo -n systemctl daemon-reload
sudo -n systemctl restart loom-serve-gfx12
wait_ready || log "WARN: not ready after final restore"
full final
log done