#!/usr/bin/env bash
# window-nq2.sh - normquant2 card window ([gpu-host]): equivalence + service
# level + timing, with the re-derived tripwire bound (rules.json).
#
# This window REOPENS the 2026-11-28 normquant STOP (trap 20: the old window
# is not amended; the new pre-registration lives in rules.json, committed
# before the first card invocation of this window).
#
# Shared staging (read-only for this window, pin-verified at pregate and in
# every phase): [user-home]/nqwin (the 2026-11-28 staging: modules,
# weights, fixtures, cap_base rows, pinned in staging_pins.json).
# This window's own results/logs/scratch: [user-home]/nqwin2 (trap 22).
#
# Phase DRYKILL: trap-29 proof by KILL: stop the service (drain + verified
#              zero, write STOPPED.flag), then send SIGTERM to this driver's
#              own PID - the INT/TERM trap must restore the service,
#              undrain, and verify a REAL completion before the driver dies.
#              Expected exit: 3, with "production verified" in the log.
# Phase DRYFAIL: trap-29 proof by FAILURE: same stop, then a deliberate
#              `false` - the ERR trap must take the same backstop path.
# Phase E     : run_eq_nq.py       - full-walk bit-exactness (G1, 152 pair
#              sites + solo + logits + outputs) + the pre-registered 8-pair
#              gate on card-captured rows, re-verified on the live base
#              (service stopped for the phase)
# Phase G2a   : run_service_level.py - fixed prompt to completion on control
#              vs the staged candidate service (in-place program swap,
#              verified restore) + 200-step decode at the 124,434 operating
#              point (secondary metric, reported + flagged)
# Phase T     : run_timing_nq2.py  - pair-chain span A/B/A: 3 pairs x
#              (A1,B,A2) x 5 replays (service stopped for the phase); the
#              tripwire bound is read from rules.json at runtime
#
# Kill backstop (trap 29): every phase writes <outdir>/STOPPED.flag after it
# stops the service and deletes it after restoring. The ERR and INT/TERM
# traps see the flag, start the service, undrain, and verify a real
# completion before aborting. G2a's program swap has its own emergency
# restore (driver finally + the live-program re-check below).
#
# usage (on [gpu-host]):  window-nq2.sh [--drykill | --dryfail | --phase-eq |
#                                    --phase-g2a | --phase-t | --all]
set -Eeuo pipefail

ROOT=[user-home]/nqwin2
WIN=$ROOT/window                      # this window's scripts (staged)
STAGING=[user-home]/nqwin          # shared staging: READ-ONLY here
REP=$ROOT/eq-results
RG2=$ROOT/g2a-results
RET=$ROOT/timing-results
RDY=$ROOT/dry-results
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PREP_LOOM=[deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom
DEV="amdgpu://$(grep -o 'GPU-[0-9a-f]*' /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf | head -1)"
GGUF=[deploy-root]/hf-cache/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/ea0c79b2ecd73669e774c8519b79bfabfddbc027/Inkling-2-Mini-UD-Q4_K_XL.gguf
GGUF_SHA=e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15
LOG=$ROOT/logs/window-nq2.log
PHASE=all
case "${1:-}" in
  --drykill) PHASE=drykill ;;
  --dryfail) PHASE=dryfail ;;
  --phase-eq) PHASE=eq ;;
  --phase-g2a) PHASE=g2a ;;
  --phase-t) PHASE=t ;;
  --all) PHASE=all ;;
esac
mkdir -p "$ROOT/logs" "$RDY"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
svc_active() { [ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ]; }

completion_ok() {
  curl -sf --max-time 60 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":24,"temperature":0.0,"enable_thinking":false}' \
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

verify_production() { # $1 = label; 600 s window: a truly cold restart takes
                     # >300 s to first completion (2026-11-28 G2a journal)
  local label=$1 i
  for i in $(seq 1 120); do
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

backstop() { # $1 = context
  local ctx=$1
  if [ -f "$REP/STOPPED.flag" ] || [ -f "$RET/STOPPED.flag" ] || [ -f "$RDY/STOPPED.flag" ]; then
    mark "!! $ctx: STOPPED.flag present - a driver died without restoring; starting $SVC"
    timeout 300 sudo -n systemctl start "$SVC" >>"$LOG" 2>&1 || true
    ( cd "$WIN" && python3 -c "import measure_span as ms; ms.undrain()" ) >>"$LOG" 2>&1 || true
  fi
  # program swap backstop: if the live program is not the control's, the
  # driver's emergency restore (or this) must put it back
  local want got
  want=$(python3 -c "import json;print(json.load(open('$STAGING/staging_pins.json'))['program_control'])" 2>/dev/null || true)
  got=$(sha256sum "$PROG" 2>/dev/null | cut -d' ' -f1 || true)
  if [ -n "$want" ] && [ "$got" != "$want" ]; then
    mark "!! $ctx: live program hash is NOT the control's - emergency restore"
    local bk
    bk=$(ls -1t [user-home]/deploy/llm.loom.pre-nq-g2a.* 2>/dev/null | grep -v sha256 | head -1 || true)
    if [ -n "$bk" ] && [ "$(sha256sum "$bk" | cut -d' ' -f1)" = "$want" ]; then
      cp -p "$bk" "$PROG"
      timeout 300 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || true
    fi
  fi
  verify_production "$ctx backstop" || exit 4
  rm -f "$REP/STOPPED.flag" "$RET/STOPPED.flag" "$RDY/STOPPED.flag"
}
trap 'rc=$?; trap - ERR INT TERM; mark "!! trap: window-nq2 failed (rc=$rc) - backstop"; backstop "trap(rc=$rc)"; exit 3' ERR
trap 'rc=$?; trap - ERR INT TERM; mark "!! trap: window-nq2 signalled (rc=$rc) - backstop"; backstop "signal(rc=$rc)"; exit 3' INT TERM

# ---------------------------------------------------------------------------
# pre-gates (read-only)
# ---------------------------------------------------------------------------
mark "=== window-nq2 start (phase=$PHASE) ==="
[ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ] || { mark "ABORT: service not active"; exit 2; }
completion_ok || { mark "ABORT: baseline completion failed (nothing changed)"; exit 2; }

python3 - "$STAGING" "$PROG" "$PREP_LOOM" "$GGUF" "$GGUF_SHA" <<'EOF' || { mark "ABORT: pin/hash pre-gate failed"; exit 2; }
import hashlib, json, os, sys
staging, prog, prep, gguf, gguf_sha = sys.argv[1:6]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
assert sha(prog) == "9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504", "live program != control"
assert sha(prep) == "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54", "live prepare moved"
assert sha(gguf) == gguf_sha, "gguf hash moved"
cand = json.load(open(os.path.join(staging, "cand_pin.json")))
assert sha(os.path.join(staging, "cand_program", "llm.loom")) == cand["sha256"], "staged candidate != pinned"
print("[pregate] core hashes verified (program, prepare, gguf, candidate)")
pins = json.load(open(os.path.join(staging, "staging_pins.json")))
for name, want in pins["modules"].items():
    assert sha(os.path.join(staging, name)) == want, f"module pin {name}"
print("[pregate] module pins verified:", len(pins["modules"]))
EOF

# target GPU (the service's) has >= 34 GB HBM total: the eq walk's peak
# working set (~27 GB: 17.4 GB pack + 8.8 GB arena + scratch) must fit once
# the service is stopped for the phase. Free-while-service-running is not
# a meaningful gate (the phase stops the service first).
python3 - <<'EOF' || { mark "ABORT: GPU headroom"; exit 2; }
import re, subprocess, sys
uid = subprocess.run(
    ["grep", "-o", "GPU-[0-9a-f]*",
     "/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"],
    capture_output=True, text=True).stdout.split()
assert uid, "service GPU unique id not found in the drop-in"
uid = uid[0].split("-", 1)[1]
up = subprocess.run(["rocm-smi", "--showuniqueid"], capture_output=True,
                    text=True, timeout=60).stdout
idx = None
for line in up.splitlines():
    m = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
    if m and m.group(2) == uid:
        idx = int(m.group(1))
        break
assert idx is not None, f"service GPU {uid} not found by rocm-smi"
out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                     capture_output=True, text=True, timeout=60).stdout
m = re.search(rf"GPU\[{idx}\]\s*:\s*VRAM Total Memory \(B\): (\d+)", out)
assert m, "VRAM total not reported"
total_gib = int(m.group(1)) / 2**30
assert total_gib >= 31.5, f"GPU[{idx}] VRAM total {total_gib:.1f} GiB < 31.5"
print(f"[pregate] GPU[{idx}] ({uid}) VRAM total {total_gib:.1f} GiB")
EOF

# ---------------------------------------------------------------------------
# Phase DRYKILL / DRYFAIL: trap-29 proofs (kill a dry run)
# ---------------------------------------------------------------------------
if [ "$PHASE" = "drykill" ] || [ "$PHASE" = "dryfail" ]; then
  mark "--- Phase $PHASE: trap-29 proof - stop, then die mid-window ---"
  ( cd "$WIN" && python3 -c "import measure_span as ms; ms.stop_service()" ) 2>&1 | tee -a "$LOG"
  ts > "$RDY/STOPPED.flag"
  mark "$PHASE: service stopped, STOPPED.flag written; now the driver dies ($([ $PHASE = drykill ] && echo 'via SIGTERM' || echo 'via failed command'))"
  if [ "$PHASE" = "drykill" ]; then
    ( sleep 5; kill -TERM "$$" ) &
    # give the signal time to arrive; if the trap does not fire the script
    # simply falls through and fails the proof below
    sleep 20
    mark "$PHASE: FALLEN THROUGH - the INT/TERM trap did not fire"
    exit 4
  else
    false   # deliberate failure -> ERR trap -> backstop
    mark "$PHASE: FALLEN THROUGH - the ERR trap did not fire"
    exit 4
  fi
fi

# ---------------------------------------------------------------------------
# Phase E
# ---------------------------------------------------------------------------
if [ "$PHASE" = "eq" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase E: on-card equivalence (G1 + 8-pair gate) ---"
  ( cd "$WIN" && python3 run_eq_nq.py "$STAGING" "$REP" ) 2>&1 | tee -a "$LOG"
fi

# ---------------------------------------------------------------------------
# Phase G2a
# ---------------------------------------------------------------------------
if [ "$PHASE" = "g2a" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase G2a: service-level token stream + 200-step secondary ---"
  ( cd "$WIN" && python3 run_service_level.py "$STAGING" "$RG2" ) 2>&1 | tee -a "$LOG"
fi

# ---------------------------------------------------------------------------
# Phase T
# ---------------------------------------------------------------------------
if [ "$PHASE" = "t" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase T: pair-chain span timing (bound from rules.json) ---"
  ( cd "$WIN" && python3 run_timing_nq2.py "$STAGING" "$RET" "$WIN/rules.json" ) 2>&1 | tee -a "$LOG"
fi

mark "=== window-nq2 done (phase=$PHASE) ==="
