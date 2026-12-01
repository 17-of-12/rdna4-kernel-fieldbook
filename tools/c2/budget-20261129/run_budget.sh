#!/usr/bin/env bash
# 2026-11-29 budget window — Inkling four-session pool budget ([gpu-host] GPU1).
#
# Makes the 4x124k configuration hold with real headroom:
#   * drop-in: --workspace_idle_ms=15000 (self-heal) + --memory_bytes 28gib -> 29gib
#   * deploy doc: a budget note recording the arithmetic (definition.options only)
# Verifies with three consecutive 4x124k ladder runs + one run at the largest
# shape the arithmetic allows, /v1/status inspected between runs.
#
# Every invocation is bounded. Production is restored from the EXIT/INT/TERM
# trap on any non-zero exit; `--dry` proves the trap restores by installing a
# sentinel drop-in, sleeping, and being killed.
set -u
B=[user-home]/budget
TS=$(date -u +%Y%m%dT%H%M%SZ)
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
DOC=[deploy-root]/deploy-fp8-4x192k-big.json
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PROG_SHA_EXPECT=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
LIMIT_EXPECT=31138512896            # 29gib
BASE=http://127.0.0.1:8402
MODE=${1:-run}
W=$B/run-$TS
BACKDROP=$B/dropin-pre-$TS.conf
BACKDOC=$B/doc-pre-$TS.json
mkdir -p "$W"
exec > >(tee -a "$W/log") 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
rc_final=1
restored=0

status_json() { curl -s -m 25 "$BASE/v1/status"; }
limit_bytes() { status_json | python3 -c '
import json,sys
d=json.load(sys.stdin); p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
r=(p.get("memory") or {}).get("retained") or {}
print(r.get("limit_bytes"))'; }
snap() { # snap <label>  -> status snapshot json + one log line
  python3 "$B/resid_probe.py" --mode status --out "$W/st-$1" > "$W/st-$1.json" 2>&1
  python3 - "$W/st-$1/record.json" "$1" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); s=d["steps"][-1]["status_after"]; r=s["retained"]
g=lambda b: None if b is None else round(b/2**30,2)
print("SNAP %-14s reg=%s phase=%s committed=%.2fGiB cached=%.2fGiB peak=%.2fGiB pending=%s releasing=%s limit=%.2fGiB" % (
  sys.argv[2], s.get("registration"), s.get("model_phase"),
  (r["committed_bytes"] or 0)/2**30, (r["cached_bytes"] or 0)/2**30,
  (r["peak_bytes"] or 0)/2**30, r.get("pending_bytes"), r.get("releasing_bytes"),
  (r["limit_bytes"] or 0)/2**30))
EOF
}

wait_ready() { # bounded wait for registration ready [+ expected limit unless $2=any]
  local want=${2:-any} i=0
  while [ $i -lt 60 ]; do
    if printf '%s' "$(status_json 2>/dev/null)" | WANT="$want" python3 -c '
import json,os,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
m=(d.get("data") or [{}])[0].get("loom",{})
p=(((d.get("server") or {}).get("resources") or {}).get("pools") or [{}])[0]
lim=((p.get("memory") or {}).get("retained") or {}).get("limit_bytes")
want=os.environ.get("WANT","any")
ok = m.get("registration")=="ready" and (want=="any" or lim==int(want))
sys.exit(0 if ok else 1)' ; then
      log "ready after ~$((i*10))s (limit=$(limit_bytes))"
      return 0
    fi
    i=$((i+1)); sleep 10
  done
  log "TIMEOUT waiting for ready"
  return 1
}

ensure_healthy() { # ready + 200, one restart allowed
  wait_ready ensure "$LIMIT_EXPECT" && smoke ensure && return 0
  log "ensure: not healthy -> one restart"
  sudo -n systemctl restart loom-serve-gfx12
  wait_ready ensure2 "$LIMIT_EXPECT" && smoke ensure2 && return 0
  return 1
}

smoke() { # one small completion, 200 required
  local body code
  body='{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":8,"temperature":1.0,"seed":7}'
  code=$(curl -s -o "$W/smoke-$1.json" -w '%{http_code}' -m 300 -H 'Content-Type: application/json' \
        -H 'X-Loom-Model: inkling-fp8-4x192k' -d "$body" "$BASE/v1/chat/completions")
  log "smoke($1) http=$code"
  [ "$code" = "200" ]
}

ladder() { # ladder <label> <depth_target>
  log "--- ladder $1 depth=$2"
  snap "pre-$1"
  log "idle 20s (trim window, --workspace_idle_ms=15000)"
  sleep 20
  local t0=$SECONDS
  timeout 900 python3 "$B/c4_ladder.py" "$1" "$2" 64 "$W/$1.json" > "$W/$1.stdout" 2>&1
  local rc=$?
  log "ladder $1 rc=$rc elapsed=$((SECONDS-t0))s"
  grep -E '^  (sess|  [0-9])|aggregate decode|REFUSING|Traceback|error' "$W/$1.stdout" | head -12
  snap "post-$1"
  return $rc
}

cleanup() {
  local rc=$?
  rc_final=$rc
  trap - EXIT INT TERM
  if [ "$MODE" = "dry" ]; then
    log "dry: trap fired (rc=$rc) -> restoring pre-change drop-in from $BACKDROP"
    sudo -n cp "$BACKDROP" "$DROPIN" && sudo -n systemctl daemon-reload && sudo -n systemctl restart loom-serve-gfx12
    local a b; a=$(sha256sum "$DROPIN" | awk '{print $1}'); b=$(sha256sum "$BACKDROP" | awk '{print $1}')
    if [ "$a" = "$b" ]; then log "dry: RESTORE PROVEN drop-in sha=$a"; echo "DRY_RESTORE_PROVEN" > "$W/verdict"; else log "dry: RESTORE FAILED"; echo "DRY_RESTORE_FAILED" > "$W/verdict"; fi
    wait_ready dry any || true
    smoke dry || true
    restored=1
    log "dry: exit rc=$rc"
    exit 0
  fi
  if [ "$rc" -ne 0 ]; then
    log "WINDOW FAILED (rc=$rc) -> restoring pre-change drop-in and doc"
    sudo -n cp "$BACKDROP" "$DROPIN"; sudo -n cp "$BACKDOC" "$DOC"
    sudo -n systemctl daemon-reload; sudo -n systemctl restart loom-serve-gfx12
    restored=1
    wait_ready restore any || true
    smoke restore || true
  fi
  log "final program sha: $(sha256sum "$PROG" | awk '{print $1}')"
  log "final drop-in sha: $(sha256sum "$DROPIN" | awk '{print $1}')"
  log "final doc sha: $(sha256sum "$DOC" | awk '{print $1}')"
  snap final
  smoke final || true
  log "exit rc=$rc (restored=$restored)"
  exit "$rc"
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------- preflight
log "mode=$MODE window=$W"
[ "$(sha256sum "$PROG" | awk '{print $1}')" = "$PROG_SHA_EXPECT" ] || { log "ABORT: program sha != deployed"; exit 3; }
systemctl is-active --quiet loom-serve-gfx12 || { log "ABORT: service not active"; exit 3; }
[ -n "$(status_json | python3 -c 'import json,sys;print(len(json.load(sys.stdin).get("data") or []))')" ] || { log "ABORT: empty /v1/models"; exit 3; }
snap preflight
[ "$(limit_bytes)" = "$LIMIT_EXPECT" ] && log "note: limit already ${LIMIT_EXPECT}" || log "current limit=$(limit_bytes) expected=${LIMIT_EXPECT}"

# ---------------------------------------------------------------- backup
sudo -n cp "$DROPIN" "$BACKDROP" && sudo -n chown austinsr:austinsr "$BACKDROP"
sudo -n cp "$DOC" "$BACKDOC" && sudo -n chown austinsr:austinsr "$BACKDOC"
( cd "$B" && sha256sum "$(basename "$BACKDROP")" > "$(basename "$BACKDROP").sha256" \
             && sha256sum "$(basename "$BACKDOC")" > "$(basename "$BACKDOC").sha256" )
log "backup: $(sha256sum "$BACKDROP")"
log "backup: $(sha256sum "$BACKDOC")"

new_dropin() { # $1 = memory size token
  cat > "$W/10-variant.conf" <<EOF
[Service]
ExecStart=
ExecStart=[deploy-root]/venv03/bin/loom-serve --device=amdgpu://GPU-df296ae94fa9916a --pool_backing=elastic --memory_bytes=$1 --workspace_idle_ms=15000 --listen=0.0.0.0:8402 --model=[deploy-root]/deploy-fp8-4x192k-big.json
Restart=on-failure
RestartSec=10
EOF
  sudo -n cp "$W/10-variant.conf" "$DROPIN"
  sudo -n systemctl daemon-reload
}

if [ "$MODE" = "dry" ]; then
  log "dry: installing sentinel drop-in (--memory_bytes=27gib) then sleeping until killed"
  new_dropin 27gib
  log "dry: sentinel drop-in sha=$(sha256sum "$DROPIN" | awk '{print $1}') (pre-change $BACKDROP)"
  # 1 s slices so SIGTERM is handled promptly (bash defers traps past a long sleep)
  i=0; while [ $i -lt 3600 ]; do sleep 1; i=$((i+1)); done
  exit 0
fi

# ---------------------------------------------------------------- apply
if [ "${SKIP_DOC:-0}" != "1" ]; then
  python3 - "$DOC" "$BACKDOC" "$TS" <<'EOF'
import json,sys
doc,back,ts=sys.argv[1],sys.argv[2],sys.argv[3]
d=json.load(open(back))
note=d["definition"]["options"].get("notes","")
add=(" FOUR-SESSION BUDGET (2026-11-29, lean-kernel docs/34 '4x configuration budget'): "
     "idle committed on a fresh service is 19.63 GiB (weights 16.19 + workspace 2.76 + storage 0.14); "
     "one 124k-deep session is charged as a 131,072-row arena slab = 2.147 GB, so four cost 8.00 GiB; "
     "4x124k therefore commits 27.63 GiB. At --memory_bytes=28gib that left 0.37 GiB (no room for any "
     "cached prefix entry); the drop-in now uses 29gib, giving 1.37 GiB spare at 4x124k. The declared "
     "context_capacity 196608 is a SINGLE/few-session ceiling: four concurrent sessions are bounded by "
     "(limit - idle committed - 1.5 GiB)/(4 x 16384 B) = 128,965 tokens each, and 4x196608 (12.0 GiB of "
     "KV against a 11.5 GiB state budget) does not fit at any allowed limit.")
if "FOUR-SESSION BUDGET" not in note:
    d["definition"]["options"]["notes"]=note+add
    open(doc,"w").write(json.dumps(d,indent=2)+"\n")
    print("doc notes updated")
else:
    print("doc notes already carry the budget note")
EOF
fi
new_dropin 29gib
log "installed drop-in sha=$(sha256sum "$DROPIN" | awk '{print $1}') doc sha=$(sha256sum "$DOC" | awk '{print $1}')"
sudo -n systemctl restart loom-serve-gfx12
wait_ready apply "$LIMIT_EXPECT" || { log "ABORT: not ready after restart (doc/flag rejected?)"; exit 4; }
snap applied
smoke apply || { log "ABORT: smoke failed after apply"; exit 5; }

# ---------------------------------------------------------------- runs
ladder r1-4x124k 184000 || log "note: r1 returned non-zero"
ladder r2-4x124k 184000 || log "note: r2 returned non-zero"
ladder r3-4x124k 184000 || log "note: r3 returned non-zero"
ladder biggest 189300 || log "note: biggest returned non-zero"

# ---------------------------------------------------------------- verdict
python3 - "$W" <<'EOF'
import json,glob,os,sys
w=sys.argv[1]
summary={"window":w,"runs":{}}
for f in ("r1-4x124k","r2-4x124k","r3-4x124k","biggest"):
    p=os.path.join(w,f+".json")
    if not os.path.exists(p):
        summary["runs"][f]={"error":"no summary written (refused or failed)"}; continue
    d=json.load(open(p))
    summary["runs"][f]={"aggregate_tok_s":d["aggregate_tok_s"],"wall_s":d["wall_s"],
                        "prompt_tokens":[r.get("prompt_tokens") for r in d["rows"]],
                        "cached":[r.get("cached_tokens") for r in d["rows"]],
                        "completed":len(d["rows"])}
json.dump(summary,open(os.path.join(w,"summary.json"),"w"),indent=1)
print(json.dumps(summary,indent=1))
EOF
grep -h "aggregate decode" "$W"/*.stdout || true
ensure_healthy || { log "FINAL: service not healthy with the new configuration"; exit 6; }
exit 0