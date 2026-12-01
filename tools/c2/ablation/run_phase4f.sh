#!/usr/bin/env bash
# PHASE 4 F-continuation: runs only the LDS section (Phase E completed in
# the parent driver run before its loop variable bug; Phase E results live
# in the same OUTROOT). Re-measures U4c as the session-paired control.
set -uo pipefail
SCR=[user-home]/c2/scratch
FIX64=[user-home]/c2/fixtures-p3-fp8
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
P_LDS16=[user-home]/c2/variants_lds16/prog_L1_U4_LDS16.loom
P_LDS4=[user-home]/c2/variants_lds4/prog_L1_U4_LDS4.loom
OUTROOT=[user-home]/c2/results/phase4-lds-s256-20261123-230552
LOG=$OUTROOT/driver.log
say() { echo "[p4f] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
MEAS_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

[ -d "$OUTROOT" ] || { say "MISSING OUTROOT $OUTROOT"; exit 1; }

sessions_note() {
  local s
  s=$(curl -s -H "X-Loom-Model: inkling-fp8-4x192k" http://127.0.0.1:8402/v1/sessions \
      | python3 -c "
import json,sys
try: d = json.load(sys.stdin)
except Exception: print('unreadable'); raise SystemExit
res = [x for x in d['data'] if x.get('resident_tokens') or x.get('request')]
print(f\"held={d['held_requests']} resident_sessions={len(res)} tokens={sum(x.get('resident_tokens',0) for x in res)} in_flight={sum(1 for x in res if x.get('request'))}\"" 2>/dev/null)
  say "sessions before $1: ${s:-unreadable}"
}

run_p4() {
  local outname=$1 prog=$2 C=$3 fix=$4 depths=$5 filter=$6 replays=$7 label=$8
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, C=$C, prog $(basename "$prog"), $depths) start ==="
  sessions_note "$outname"
  C25_SPLITS=$C timeout 1800 python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$fix" --out "$out" --depths "$depths" --p3 \
      --case-filter "$filter" --replays "$replays" \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[p4f]   /' | tee -a "$LOG"
  fi
  return $rc
}

u4_measure() {
  run_p4 "$1" "$P_U4" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "phase4_U4_s64_$1"
}

FAILED=""
say "##### PHASE F (continuation): LDS K/V sharing on U4, C=64 #####"
u4_measure U4c2 || { say "U4 control FAILED - aborting"; exit 1; }
for V in LDS16 LDS4; do
  case $V in LDS16) PP=$P_LDS16;; LDS4) PP=$P_LDS4;; esac
  if run_p4 "${V}_oracle_8192" "$PP" 64 "$FIX64" "8192" '.*' 1 "${V}_oracle_8192_fullP3"; then
    run_p4 "$V" "$PP" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "${V}_on_U4_C64" \
      || FAILED="$FAILED $V"
  else
    say "$V oracle FAILED at 8192 - $V discarded per spec (no measurement)"
    FAILED="$FAILED $V"
  fi
  case $V in LDS16) B=d2;; LDS4) B=e2;; esac
  u4_measure "U4$B" || FAILED="$FAILED U4$B"
done

if [ -n "$FAILED" ]; then
  say "phase4f done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "phase4f done: $OUTROOT"
