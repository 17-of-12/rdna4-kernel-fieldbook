#!/usr/bin/env bash
# 2026-11-29 heal window.
# Config: --memory_bytes=28gib --parameter_idle_ms=15000   (NO --workspace_idle_ms)
#   * 28gib without the workspace trim measured the lowest peak (25.32 GiB) and
#     the only run with real headroom at the peak (2.68 GiB spare).
#   * the terminal failure leaves params committed 0.00 / cached ~28.5 GiB, so
#     the unpinned-parameter idle trim is the lever that can free it.
# Three consecutive 4x124k rounds; after any failed registration poll for
# self-heal for up to 120 s.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/heal-$TS
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PREV=$B/dropin-pre-20261129T123236Z.conf
BASE=http://127.0.0.1:8402
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  log "cleanup rc=$rc"
  if [ "$rc" -ne 0 ]; then
    log "WINDOW FAILED -> restoring pre-change drop-in and restarting"
    sudo -n cp "$PREV" "$DROPIN"; sudo -n systemctl daemon-reload; sudo -n systemctl restart loom-serve-gfx12
    sleep 20; smoke restored || true
  fi
  full final; log "service $(systemctl is-active loom-serve-gfx12)"
  log "program sha $(sha256sum "$PROG" | awk '{print $1}')"
  log "drop-in sha $(sha256sum "$DROPIN" | awk '{print $1}')"
  exit "$rc"
}
trap cleanup EXIT INT TERM
full() {
  curl -s -m 25 "$BASE/v1/status" > "$W/full-$1.json"
  python3 - "$W/full-$1.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); g=lambda b:(b or 0)/2**30
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
mem=p.get("memory") or {}; r=mem.get("retained") or {}
print("STATUS %-9s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f ws=%5.2f storage=%.2f params=%5.2f limit=%5.2f idle=%s" % (
  sys.argv[2], m.get("registration"), g(r.get("committed_bytes")), g(r.get("cached_bytes")),
  g(r.get("peak_bytes")), g((mem.get("workspace") or {}).get("committed_bytes")),
  g((mem.get("storage") or {}).get("committed_bytes")),
  g(((m.get("parameters") or {}).get("primary") or {}).get("committed_bytes")),
  g(r.get("limit_bytes")), p.get("idle")))
EOF
}
reg() { python3 -c '
import json,sys
d=json.load(open(sys.argv[1])); print((d.get("data") or [{}])[0].get("loom",{}).get("registration"))' "$W/full-$1.json"; }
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
  log "TIMEOUT ready"; return 1
}
smoke() {
  local code
  code=$(curl -s -o "$W/smoke-$1.json" -w '%{http_code}' -m 300 -H 'Content-Type: application/json' \
    -H 'X-Loom-Model: inkling-fp8-4x192k' \
    -d '{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":8,"temperature":1.0,"seed":7}' \
    "$BASE/v1/chat/completions")
  log "smoke($1) http=$code"; [ "$code" = "200" ]
}
round_() {
  local lbl=$1 t0=$SECONDS
  full "pre-$lbl"
  if [ "$(reg "pre-$lbl")" != ready ]; then
    log "$lbl: registration $(reg "pre-$lbl") -> polling for self-heal up to 120 s"
    local i=0
    while [ $i -lt 6 ]; do sleep 20; i=$((i+1)); full "heal-$lbl-t$((i*20))"
      log "  t=$((i*20))s reg=$(reg "heal-$lbl-t$((i*20))")"
      [ "$(reg "heal-$lbl-t$((i*20))")" = ready ] && { log "  SELF-HEALED after $((i*20))s"; return 0; }
    done
    log "$lbl: no self-heal within 120 s"; return 1
  fi
  sleep 30
  timeout 1200 python3 "$B/c4_ladder.py" "$lbl" 184000 64 "$W/$lbl.json" > "$W/$lbl.stdout" 2>&1
  log "round $lbl rc=$? elapsed=$((SECONDS-t0))s"
  grep -E '^  +[0-9]|aggregate decode' "$W/$lbl.stdout" | head -8
  full "post-$lbl"; log "post-$lbl reg=$(reg "post-$lbl")"
}
log "heal window $W"
cat > "$W/dropin-heal.conf" <<EOF
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a --pool_backing=elastic --memory_bytes=28gib --parameter_idle_ms=15000 --listen=0.0.0.0:8402 --model=[deploy-root]/deploy-fp8-4x192k-big.json
Restart=on-failure
RestartSec=10
EOF
sudo -n cp "$W/dropin-heal.conf" "$DROPIN"; sudo -n systemctl daemon-reload
log "installed drop-in sha=$(sha256sum "$DROPIN" | awk '{print $1}')"
sudo -n systemctl restart loom-serve-gfx12
wait_ready || { log "ABORT not ready"; exit 4; }
smoke warm || { log "ABORT warm smoke"; exit 5; }
sleep 25; full warm
round_ r1 || log "r1 did not produce a clean round"
round_ r2 || log "r2 did not produce a clean round"
round_ r3 || log "r3 did not produce a clean round"
python3 - "$W" <<'EOF'
import json,os,sys
w=sys.argv[1]
for lbl in ("r1","r2","r3"):
    p=os.path.join(w,lbl+".json")
    if not os.path.exists(p): print(lbl,"NO SUMMARY"); continue
    d=json.load(open(p)); rows=d["rows"]
    print("%s agg=%.2f tok/s completed=%d/%d prompts=%s" % (
      lbl, d["aggregate_tok_s"], sum(1 for r in rows if r.get("tok_s")), len(rows),
      [r.get("prompt_tokens") for r in rows]))
EOF
smoke final-verify || { log "final smoke failed"; exit 8; }
log "WINDOW OK"