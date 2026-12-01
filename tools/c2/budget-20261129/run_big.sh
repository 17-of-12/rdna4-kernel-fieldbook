#!/usr/bin/env bash
# 2026-11-29 largest-shape + self-heal window.
# Config unchanged (the one just proven repeatable):
#   --memory_bytes=28gib --parameter_idle_ms=15000   (no --workspace_idle_ms)
# Round: 4 x ~190k prompt tokens (depth 281000) -> 4 x 196,608 is the doc ceiling;
# 190k is just under it. Two outcomes, both useful:
#   * 4/4  -> the four-session ceiling is the doc's 196,608, not 124k;
#   * refused -> the terminal failure is induced on purpose and the
#     --parameter_idle_ms=15000 trim's self-heal is measured (up to 240 s).
# Either way the service is left ready + completion 200.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/big-$TS
BASE=http://127.0.0.1:8402
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
full() {
  curl -s -m 25 "$BASE/v1/status" > "$W/full-$1.json"
  python3 - "$W/full-$1.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); g=lambda b:(b or 0)/2**30
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
mem=p.get("memory") or {}; r=mem.get("retained") or {}
print("STATUS %-10s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f ws=%5.2f params=%5.2f limit=%5.2f" % (
  sys.argv[2], m.get("registration"), g(r.get("committed_bytes")), g(r.get("cached_bytes")),
  g(r.get("peak_bytes")), g((mem.get("workspace") or {}).get("committed_bytes")),
  g(((m.get("parameters") or {}).get("primary") or {}).get("committed_bytes")),
  g(r.get("limit_bytes"))))
EOF
}
reg() { python3 -c '
import json,sys
d=json.load(open(sys.argv[1])); print((d.get("data") or [{}])[0].get("loom",{}).get("registration"))' "$W/full-$1.json"; }
smoke() {
  local code
  code=$(curl -s -o "$W/smoke-$1.json" -w '%{http_code}' -m 300 -H 'Content-Type: application/json' \
    -H 'X-Loom-Model: inkling-fp8-4x192k' \
    -d '{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":8,"temperature":1.0,"seed":7}' \
    "$BASE/v1/chat/completions")
  log "smoke($1) http=$code"; [ "$code" = "200" ]
}
log "big window $W"
log "drop-in sha $(sha256sum /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)"
full pre
sleep 30
timeout 1500 python3 "$B/c4_ladder.py" big-4x190k 281000 64 "$W/big.json" > "$W/big.stdout" 2>&1
log "run rc=$?"
grep -E '^  +[0-9]|aggregate decode|REFUSING' "$W/big.stdout" | head -8
full post
if [ "$(reg post)" != ready ]; then
  i=0
  while [ $i -lt 12 ]; do
    sleep 20; i=$((i+1)); full "heal-t$((i*20))"
    log "  t=$((i*20))s reg=$(reg "heal-t$((i*20))")"
    [ "$(reg "heal-t$((i*20))")" = ready ] && { log "SELF-HEALED after $((i*20))s"; break; }
  done
fi
if [ "$(reg post)" != ready ] && [ "$(reg final 2>/dev/null || echo x)" != ready ]; then
  log "no self-heal -> restart (same drop-in) to leave production verified"
  sudo -n systemctl restart loom-serve-gfx12; sleep 25; smoke recover || true
fi
full final
log "service $(systemctl is-active loom-serve-gfx12) reg=$(reg final)"
log done