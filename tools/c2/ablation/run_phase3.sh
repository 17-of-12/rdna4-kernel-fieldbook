#!/usr/bin/env bash
# PHASE 3 driver: split-count sweep (32 / 96 / 128 vs the shipped 64) on U4.
#
# Each variant is a complete N-split program (make_splits.py, count-asserted:
# grid, pm/pl/po views, s_eff caps, dead-split range assumptions, combine
# reduction, decode scratch budget all agree on C) paired against refs
# regenerated for C (make_p3subsets.py, C25_SPLITS=C) and a check file
# regenerated with C25_SPLITS=C (gen_checks25.py hook).
#
# GATE: full P3-fp8 matrix at 8192 (50 cells incl. the _swap_ negative
# control, which must fail the oracle; the shallow pos cells are the
# dead-split shapes - a wrong geometry shows up as garbage there) for each
# variant, before any measurement. Tolerance atol/rtol 0.005.
#
# PAIRING (METHODOLOGY: paired baselines, same session, state the
# denominator): the U4 s64 control (canonical variants_u4 program + the
# original fixtures-p3-fp8) is re-measured before AND after each variant in
# the same session. Ratios are variant / bracketing U4; both brackets are
# reported (in-session L1 drift is ~10%, so the bracketing pair bounds it).
#
# CELLS: one-deep (pos{ctx-1}_l1) and four-deep (s4deepx_l1) at
# 184000 and 196608, 5 replays each.
#
# WORKSPACE COST (do_scratch, decode, per token = 12480*C B; t=16 launch):
#   C=32:  399360 B/tok   6.09 MiB/launch
#   C=64:  798720 B/tok  12.19 MiB/launch   (shipped budget)
#   C=96: 1198080 B/tok  18.28 MiB/launch
#   C=128:1597440 B/tok  24.38 MiB/launch
#
# CONTEXT EVICTION NOTE (required by the task's hard rule before using
# --allow-context-eviction): recorded per run below from /v1/sessions.
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX64=[user-home]/c2/fixtures-p3-fp8
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/phase3-splits-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p3] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
MEAS_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

for C in 32 96 128; do
  [ -f "[user-home]/c2/variants_s$C/prog_L1_U4_s$C.loom" ] \
    || { say "MISSING program for C=$C"; exit 1; }
  [ -d "$FIX64-s$C" ] || { say "MISSING fixtures for C=$C"; exit 1; }
done

# Bind provenance: program + fixture shas at driver start.
sha256sum "$P_U4" \
  [user-home]/c2/variants_s32/prog_L1_U4_s32.loom \
  [user-home]/c2/variants_s96/prog_L1_U4_s96.loom \
  [user-home]/c2/variants_s128/prog_L1_U4_s128.loom >> "$LOG"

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

# run_p3 outname prog splits fix depths filter replays label
run_p3() {
  local outname=$1 prog=$2 C=$3 fix=$4 depths=$5 filter=$6 replays=$7 label=$8
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, C=$C, prog $(basename "$prog"), $depths) start ==="
  sessions_note "$outname"
  C25_SPLITS=$C python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$fix" --out "$out" --depths "$depths" --p3 \
      --case-filter "$filter" --replays "$replays" \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[p3]   /' | tee -a "$LOG"
  fi
  return $rc
}

u4_measure() {  # u4_measure name
  run_p3 "$1" "$P_U4" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "phase3_U4_s64_$1"
}

FAILED=""

# ---- U4 s64 control (bracket a) ----
u4_measure U4a || { say "U4 control A FAILED - aborting (harness, not variant)"; exit 1; }

for C in 32 96 128; do
  # ---- oracle gate: full 8192 matrix (1 replay) ----
  if run_p3 "s${C}_oracle_8192" "[user-home]/c2/variants_s$C/prog_L1_U4_s$C.loom" \
      "$C" "$FIX64-s$C" "8192" '.*' 1 "s${C}_oracle_8192_fullP3"; then
    # ---- paired measurement (5 replays) ----
    run_p3 "s${C}" "[user-home]/c2/variants_s$C/prog_L1_U4_s$C.loom" \
      "$C" "$FIX64-s$C" "184000,196608" "$MEAS_FILTER" 5 "s${C}_s4deepx+onedeep" \
      || FAILED="$FAILED $C"
  else
    say "s$C oracle FAILED at 8192 - s$C discarded per spec (no measurement)"
    FAILED="$FAILED $C"
  fi
  # ---- bracketing control after the variant ----
  case $C in 32) B=b;; 96) B=c;; 128) B=d;; esac
  u4_measure "U4$B" || FAILED="$FAILED U4$B"
done

if [ -n "$FAILED" ]; then
  say "phase3 done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "phase3 done: $OUTROOT"
