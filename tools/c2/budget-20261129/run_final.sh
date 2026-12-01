#!/usr/bin/env bash
# 2026-11-29 FINAL budget window.
# Config under test: --memory_bytes=29gib --workspace_idle_ms=600000
#   (15 s trim measured to make a 4x124k round marginal: 3/4, 3/4, then 4/4;
#    a 10 min trim keeps the arena resident during a burst and still trims
#    the ratchet after quiet.)
# Three consecutive 4x124k rounds, then one round at the largest planned shape
# (4x128k), /v1/status inspected between every round.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/final-$TS
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
DOC=[deploy-root]/deploy-fp8-4x192k-big.json
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PREV=$B/dropin-pre-20261129T123236Z.conf        # pre-change production drop-in (28gib, no idle flag)
BASE=http://127.0.0.1:8402
LIMIT_EXPECT=31138512896
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
FAILED=0
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  log "cleanup rc=$rc"
  if [ "$rc" -ne 0 ]; then
    log "WINDOW FAILED -> restoring pre-change drop-in $PREV and restarting"
    sudo -n cp "$PREV" "$DROPIN"; sudo -n systemctl daemon-reload; sudo -n systemctl restart loom-serve-gfx12
    sleep 20
    curl -s -m 20 "$BASE/v1/status" > "$W/full-restored.json"
    smoke restored || true
  fi
  full final
  log "program sha $(sha256sum "$PROG" | awk '{print $1}')"
  log "drop-in sha $(sha256sum "$DROPIN" | awk '{print $1}')"
  log "service $(systemctl is-active loom-serve-gfx12)"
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
print("STATUS %-10s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f ws=%5.2f storage=%.2f params=%5.2f limit=%5.2f idle=%s" % (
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
round_() { # round_ <label> <depth>
  local lbl=$1 depth=$2 t0=$SECONDS
  full "pre-$lbl"; log "pre-$lbl reg=$(reg "pre-$lbl")"
  if [ "$(reg "pre-$lbl")" != ready ]; then
    log "not ready -> recovery restart before $lbl"
    sudo -n systemctl restart loom-serve-gfx12; wait_ready; smoke "recover-$lbl"; full "pre2-$lbl"
  fi
  sleep 30
  timeout 1200 python3 "$B/c4_ladder.py" "$lbl" "$depth" 64 "$W/$lbl.json" > "$W/$lbl.stdout" 2>&1
  local rc=$?
  log "round $lbl rc=$rc elapsed=$((SECONDS-t0))s"
  grep -E '^  +[0-9]|aggregate decode|REFUSING' "$W/$lbl.stdout" | head -8
  full "post-$lbl"; log "post-$lbl reg=$(reg "post-$lbl")"
  return $rc
}

log "final window $W"
[ "$(sha256sum "$PROG" | awk '{print $1}')" = 113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224 ] || { log "ABORT program sha"; exit 3; }
[ -f "$PREV" ] || { log "ABORT no pre-change drop-in backup"; exit 3; }
cat > "$W/dropin-final.conf" <<EOF
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a --pool_backing=elastic --memory_bytes=29gib --workspace_idle_ms=600000 --listen=0.0.0.0:8402 --model=[deploy-root]/deploy-fp8-4x192k-big.json
Restart=on-failure
RestartSec=10
EOF
sudo -n cp "$W/dropin-final.conf" "$DROPIN"; sudo -n systemctl daemon-reload
log "installed drop-in sha=$(sha256sum "$DROPIN" | awk '{print $1}')"
sudo -n systemctl restart loom-serve-gfx12
wait_ready || { log "ABORT not ready"; exit 4; }
smoke warm || { log "ABORT warm smoke"; exit 5; }
sleep 20; full warm

round_ r1-4x124k 184000
round_ r2-4x124k 184000
round_ r3-4x124k 184000
round_ big-4x128k 189300

python3 - "$W" <<'EOF'
import json,os,sys
w=sys.argv[1]; out={}
for lbl in ("r1-4x124k","r2-4x124k","r3-4x124k","big-4x128k"):
    p=os.path.join(w,lbl+".json")
    out[lbl]=({"error":"no summary (refused/failed)"} if not os.path.exists(p) else
              {"agg_tok_s":json.load(open(p))["aggregate_tok_s"],
               "prompts":[r.get("prompt_tokens") for r in json.load(open(p))["rows"]],
               "completed":len(json.load(open(p))["rows"])})
json.dump(out,open(os.path.join(w,"summary.json"),"w"),indent=1)
print(json.dumps(out,indent=1))
EOF
ok=1
for l in r1-4x124k r2-4x124k r3-4x124k big-4x128k; do [ -f "$W/$l.json" ] || ok=0; done
[ "$ok" = 1 ] || { log "INCOMPLETE: at least one round produced no summary"; exit 7; }
smoke final-verify || { log "final smoke failed"; exit 8; }
log "WINDOW OK"