#!/usr/bin/env bash
# window-[gpu-host].sh - swas32 card window: equivalence + timing phases ([gpu-host]).
#
# Phase E: run_equiv.py   - both arms run their OWN split->combine_l1->
#                           combine_l1_merge chain on the production card,
#                           byte-identical emulator-gate fixtures (service
#                           drained+stopped for the phase, restored verified)
# Phase T: run_timing.py  - A/B dispatch timing of g_ink_attn_split_swa_span
#                           (verdict) + g_ink_attn_combine_l1 (secondary) at
#                           the t=4 operating shape, 3 pairs x (A1,B,A2) x
#                           5 replays interleaved (service drained+stopped,
#                           restored verified)
#
# Kill backstop (trap 29): each python driver writes <outdir>/STOPPED.flag
# after it stops the service and deletes it after it restores. If a driver
# dies without restoring (SIGKILL, OOM), this script's ERR trap sees the
# flag, starts the service, undrains, and verifies a real completion - then
# aborts the window. Proven by the --dry-kill mode: one arm of the
# equivalence phase is killed mid-window and the backstop must restore
# production (verified by hash + completion) before anything else runs.
#
# usage (on [gpu-host]):  window-[gpu-host].sh [--dry-kill | --phase-eq | --phase-t]
set -Eeuo pipefail

ROOT=[user-home]/swas32-win
EQ=$ROOT/staging
TIM=$ROOT/tim
RESEQ=$ROOT/eq-results
RETIM=$ROOT/timing-results
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
LOG=$ROOT/logs/window-[gpu-host].log
DRYKILL=0
PHASE=all
[ "${1:-}" = "--dry-kill" ] && DRYKILL=1
[ "${1:-}" = "--phase-eq" ] && PHASE=eq
[ "${1:-}" = "--phase-t" ] && PHASE=t
mkdir -p "$ROOT/logs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
svc_active() { [ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ]; }

completion_ok() { # a REAL completion, not an endpoint 200 (content or
  # reasoning_content non-empty - mirrors measure_span.restore's gate)
  curl -sf --max-time 60 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":24,"temperature":0.0}' \
    2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    m = d["choices"][0]["message"]
    c, r = m.get("content"), m.get("reasoning_content")
    sys.exit(0 if (isinstance(c, str) and c.strip()) or (isinstance(r, str) and r.strip()) else 1)
except Exception:
    sys.exit(1)
' || return 1
  return 0
}

verify_production() { # $1 = label
  local label=$1 i
  for i in $(seq 1 36); do
    if svc_active && curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then
      break
    fi
    sleep 5
  done
  if svc_active && completion_ok; then
    mark "$label: production verified active + real completion"
    return 0
  fi
  mark "$label: PRODUCTION NOT VERIFIED - manual intervention required"
  return 1
}

backstop() { # $1 = context - service may be down if a driver was killed
  local ctx=$1
  if [ -f "$RESEQ/STOPPED.flag" ] || [ -f "$RETIM/STOPPED.flag" ]; then
    mark "!! $ctx: STOPPED.flag present - a driver died without restoring; starting $SVC"
    timeout 300 sudo -n systemctl start "$SVC" >>"$LOG" 2>&1 || true
    # the service starts 'open' after a fresh boot; verify admission with the
    # pinned measure_span undrain gate (retry through the model-load window)
    ( cd "$ROOT" && python3 -c "import measure_span as ms; ms.undrain()" ) >>"$LOG" 2>&1 || true
  fi
  verify_production "$ctx backstop" || exit 4
  rm -f "$RESEQ/STOPPED.flag" "$RETIM/STOPPED.flag"
}
trap 'rc=$?; mark "!! trap: window-[gpu-host] failed (rc=$rc) - backstop"; backstop "trap(rc=$rc)"; exit 3' ERR

# ---------------------------------------------------------------------------
# pre-gates (read-only)
# ---------------------------------------------------------------------------
mark "=== window-[gpu-host] start (dry-kill=$DRYKILL phase=$PHASE) ==="
[ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ] || { mark "ABORT: service not active"; exit 2; }
completion_ok || { mark "ABORT: baseline completion failed (nothing changed)"; exit 2; }
# every staged artifact must hash to the pre-registered manifest
python3 - "$ROOT" <<'EOF' || { mark "ABORT: staging manifest mismatch"; exit 2; }
import hashlib, json, sys
root = sys.argv[1]
man = json.load(open(f"{root}/staging-manifest.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
bad = []
for rel, want in man.items():
    p = f"{root}/{rel}"
    try:
        got = sha(p)
    except FileNotFoundError:
        bad.append(f"{rel}: missing"); continue
    if got != want:
        bad.append(f"{rel}: {got} != {want}")
if bad:
    print("manifest mismatches:", *bad[:8], sep="\n  ", file=sys.stderr)
    sys.exit(1)
print(f"manifest ok: {len(man)} files hash-verified on the card")
EOF
mark "pre-gates ok"

# ---------------------------------------------------------------------------
# DRY-KILL: one equivalence arm, killed mid-window; the backstop must restore
# ---------------------------------------------------------------------------
if [ "$DRYKILL" = "1" ]; then
  mark "--- dry-kill: launching run_equiv.py (SWAS32_DRY=1, 1 arm) to be SIGKILLed mid-window ---"
  rm -rf "$RESEQ"
  mkdir -p "$RESEQ"
  # run python directly (no subshell): $! must be the driver's own PID so the
  # SIGKILL lands on it; run_equiv resolves measure_span via its own directory
  SWAS32_DRY=1 python3 "$ROOT/run_equiv.py" "$EQ" "$RESEQ" >>"$ROOT/logs/drykill.log" 2>&1 &
  DRYPID=$!
  # wait until the driver has stopped the service (flag written), up to 6 min
  # (drain+stop ~1 min; warmup module compile on a cold cache can take more)
  KILLED=0
  for i in $(seq 1 72); do
    if [ -f "$RESEQ/STOPPED.flag" ]; then
      sleep 20   # let it get into a real benchmark invocation
      kill -9 "$DRYPID" 2>/dev/null || true
      KILLED=1
      break
    fi
    if ! kill -0 "$DRYPID" 2>/dev/null; then
      mark "ABORT: dry-run driver exited before the stop (rc unknown) - see logs/drykill.log"; exit 2
    fi
    sleep 5
  done
  [ "$KILLED" = "1" ] || { mark "ABORT: driver never stopped the service in 6 min"; exit 2; }
  mark "dry-kill: SIGKILLed the driver mid-window (service stopped, flag set) - watching the backstop"
  wait "$DRYPID" 2>/dev/null && rc=0 || rc=$?
  mark "dry-kill: driver reaped (rc=$rc, SIGKILL expected) - running backstop"
  backstop "dry-kill"
  if [ -f "$RESEQ/STOPPED.flag" ] || ! verify_production "dry-kill"; then
    mark "DRY-KILL FAIL: production not restored by the backstop"; exit 4
  fi
  mark "DRY-KILL PASS: backstop restored production (active + verified completion)"
  python3 - "$ROOT" "$rc" <<'EOF'
import json, sys
rec = {"window": "swas32-card", "stage": "dry-kill", "pass": True,
       "note": "driver SIGKILLed after it stopped the service; window-[gpu-host].sh "
               "ERR/backstop started the service and verified a real completion",
       "driver_rc_at_kill": int(sys.argv[2])}
with open(f"{sys.argv[1]}/dry-kill-verdict.json", "w") as fh:
    json.dump(rec, fh, indent=1); fh.write("\n")
EOF
  mark "=== window-[gpu-host] dry-kill complete ==="
  exit 0
fi

# ---------------------------------------------------------------------------
# Phase E: equivalence
# ---------------------------------------------------------------------------
if [ "$PHASE" != "t" ]; then
mark "--- Phase E: on-card equivalence (2 arms x 2 shapes x 3 stages) ---"
rm -rf "$RESEQ"
mkdir -p "$RESEQ"
timeout -k 30 5400 python3 "$ROOT/run_equiv.py" "$EQ" "$RESEQ" >>"$ROOT/logs/equiv.log" 2>&1 \
  || { mark "ABORT: run_equiv.py failed - see logs/equiv.log"; backstop "equiv-fail"; exit 3; }
mark "Phase E done: $(tail -1 "$ROOT/logs/equiv.log")"
verify_production "post-eq"
fi

# ---------------------------------------------------------------------------
# Phase T: timing
# ---------------------------------------------------------------------------
if [ "$PHASE" != "eq" ]; then
mark "--- Phase T: A/B timing (2 kernels x 3 pairs x 3 blocks x 5 replays) ---"
rm -rf "$RETIM"
mkdir -p "$RETIM"
timeout -k 30 9000 python3 "$ROOT/run_timing.py" "$TIM" "$RETIM" >>"$ROOT/logs/timing.log" 2>&1 \
  || { mark "ABORT: run_timing.py failed - see logs/timing.log"; backstop "timing-fail"; exit 3; }
mark "Phase T done: $(tail -1 "$ROOT/logs/timing.log")"
verify_production "post-timing"
fi

mark "=== window-[gpu-host] complete (phase=$PHASE), production verified ==="
