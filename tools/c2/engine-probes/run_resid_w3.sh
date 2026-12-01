#!/bin/bash
# W3: 28 GiB + --workspace_idle_ms=15000 (idle trim of workspace/arena slabs).
# Question: does trimming the arena-committed ratchet between deep rounds
# restore repeated 4x124k admission (the incident shape)?
#
# Stages (fresh service):
#   A: 4x60k  (max_new 8)          -> committed should ratchet up
#   B: 4x60k  (fresh salt)         -> plateau
#   -- 25 s idle (trim window: > 15 s)
#   C: 4x124k (max_new 32768, abort @3 s = full-shape admission, prefill only)
#   -- 25 s idle
#   D: 4x124k (fresh salt)
# Committed/cached are recorded by the probe around every stage.
set -u
cd "$(dirname "$0")"
BASE=${BASE:-http://127.0.0.1:8402}
OUT=${OUT:-[user-home]/resid/run-w3-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"
LOG="$OUT/run.log"

stage() { # label, depth, max_new, abort_after_s
  local label=$1 depth=$2 maxnew=$3 abort=$4
  echo "== $label $(date -u +%T)" | tee -a "$LOG"
  python3 -u resid_probe.py --mode runs --base "$BASE" --out "$OUT/$label" \
    --depth "$depth" --concurrent 4 --rounds 1 --max-new "$maxnew" \
    --abort-after-s "$abort" 2>&1 | tee -a "$LOG" | grep -E 'DONE|error' | head -5
}

# wait for the service (model load)
for i in $(seq 1 60); do
  S=$(curl -s -m 5 "$BASE/v1/status" 2>/dev/null | python3 -c "
import json,sys
try:
  d = json.load(sys.stdin)
  loom = (d.get('data') or [{}])[0].get('loom') or {}
  r = loom.get('registration')
  print(r if isinstance(r, str) else ((r or {}).get('status') or '?'))
except Exception:
  print('?')" 2>/dev/null)
  echo "boot+$((i*5))s: $S" | tee -a "$LOG"
  [ "$S" = "ready" ] && break
  sleep 5
done

stage A-60k   61440   8        0
stage B-60k   61440   8        0
echo "== idle trim window 25s" | tee -a "$LOG"; sleep 25
stage C-124k  124224  32768    3
echo "== idle trim window 25s" | tee -a "$LOG"; sleep 25
stage D-124k  124224  32768    3
echo "W3 DONE: $OUT"
