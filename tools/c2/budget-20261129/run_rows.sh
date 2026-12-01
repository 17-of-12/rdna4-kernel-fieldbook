#!/usr/bin/env bash
# 2026-11-29 rows ladder — what does ONE deep row actually cost the elastic pool?
# Runs the live service with the current drop-in, then 1,2,3,4 concurrent 124k
# sessions in sequence, snapshotting /v1/status before/after each round.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
W=$B/rows-$TS
BASE=http://127.0.0.1:8402
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
trap 'log "trap exit rc=$?"' EXIT
trap 'log "TERM/INT"; exit 9' INT TERM

status_json() { curl -s -m 25 "$BASE/v1/status"; }
snap() {
  python3 "$B/resid_probe.py" --mode status --out "$W/st-$1" > "$W/st-$1.json" 2>&1
  python3 - "$W/st-$1/record.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); s=d["steps"][-1]["status_after"]; r=s["retained"]
p=(((json.load(open(sys.argv[1])).get("steps") or [{}])[-1].get("status_after") or {}))
print("SNAP %-12s reg=%-6s committed=%6.2f cached=%6.2f peak=%6.2f limit=%5.2f" % (
  sys.argv[2], s.get("registration"), (r["committed_bytes"] or 0)/2**30,
  (r["cached_bytes"] or 0)/2**30, (r["peak_bytes"] or 0)/2**30, (r["limit_bytes"] or 0)/2**30))
EOF
}
wait_ready() {
  local i=0
  while [ $i -lt 60 ]; do
    if status_json | python3 -c '
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
m=(d.get("data") or [{}])[0].get("loom",{})
sys.exit(0 if m.get("registration")=="ready" else 1)' ; then
      log "ready after ~$((i*10))s"; return 0
    fi
    i=$((i+1)); sleep 10
  done
  log "TIMEOUT ready"; return 1
}

round_() { # round_ <n>
  local n=$1 t0=$SECONDS
  log "--- round nsess=$n"
  snap "pre$n"
  sleep 25
  timeout 900 python3 "$B/c4_ladder.py" "rows-n$n" 184000 64 "$W/n$n.json" --nsess "$n" > "$W/n$n.stdout" 2>&1
  local rc=$?
  log "round n=$n rc=$rc elapsed=$((SECONDS-t0))s"
  grep -E '^  +[0-9]|aggregate decode|REFUSING' "$W/n$n.stdout" | head -8
  snap "post$n"
  return $rc
}

log "rows window $W"
log "drop-in: $(sha256sum /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)"
systemctl is-active --quiet loom-serve-gfx12 || { log "ABORT: inactive"; exit 3; }
snap start
round_ 1; round_ 2; round_ 3; round_ 4
log "verdict: $(python3 - "$W" <<'EOF'
import json,os,sys
w=sys.argv[1]
for n in (1,2,3,4):
    p=os.path.join(w,"n%d.json"%n)
    if not os.path.exists(p): print("n=%d: NO SUMMARY"%n); continue
    d=json.load(open(p))
    print("n=%d: completed=%d agg=%.2f tok/s prompts=%s"%(n,len(d["rows"]),d["aggregate_tok_s"],
        [r.get("prompt_tokens") for r in d["rows"]]))
EOF
)"
log "done"