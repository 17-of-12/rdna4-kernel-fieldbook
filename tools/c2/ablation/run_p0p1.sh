#!/usr/bin/env bash
# P0 + P1 (U4) driver for the reviewer's ranked kernel experiments (runs on [gpu-host]).
#
# PHASE 0 - paired baseline in one session: generic + L1 on s4deepx at
#   184,000 and 196,608, 5 replays each, same fixtures. Everything later is
#   compared against THIS session's L1 number, not against 6.004 from a
#   previous day. P0b repeats the pair to bracket the U4 block.
#
# PHASE 1 - U4 (four-key within-page unrolling of the L1 far path).
#   P1_oracle_8192: FULL P3-fp8 matrix at 8192 (50 cells incl. the _swap_
#   negative control), 1 replay each - correctness first, oracle-gated.
#   P1: U4 s4deepx at 184,000 + 196,608, 5 replays, oracle-gated.
#
# Fixtures: [user-home]/c2/fixtures-p3-fp8 (make_p3subsets.py; 8192
# byte-verified against fixtures-smoke; same set for every run here).
#
# CONTEXT EVICTION NOTE (required by the task's hard rule before using
# --allow-context-eviction): at driver start the service held four COMPLETED
# sessions with no in-flight requests (held_requests=0): id=29 (304 tokens),
# id=30 (4,512), id=31 (19,024), id=32 (195,584) - 219,424 resident KV tokens
# total. All are finished generations, not live agent contexts; stopping the
# service evicts them and forces a re-prefill if they are ever resumed.
# Re-check /v1/sessions before each run and record any new resident session
# in driver.log.
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX=[user-home]/c2/fixtures-p3-fp8
P_L1=$AB/variants/prog_L1.loom
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/p0p1-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p01] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }

sessions_note() {
  local s
  s=$(curl -s -H "X-Loom-Model: inkling-fp8-4x192k" http://127.0.0.1:8402/v1/sessions \
      | python3 -c "
import json,sys
try: d = json.load(sys.stdin)
except Exception: print('unreadable'); raise SystemExit
res = [x for x in d['data'] if x.get('resident_tokens') or x.get('request')]
print(f\"held={d['held_requests']} resident_sessions={len(res)} tokens={sum(x.get('resident_tokens',0) for x in res)} in_flight={sum(1 for x in res if x.get('request'))}\")" 2>/dev/null)
  say "sessions before $1: ${s:-unreadable}"
}

run_p3() {
  local outname=$1 prog=$2 depths=$3 filter=$4 replays=$5 label=$6
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, prog $(basename "$prog")) start ==="
  sessions_note "$outname"
  python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$FIX" --out "$out" --depths "$depths" --p3 \
      --case-filter "$filter" --replays "$replays" \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[p01]   /' | tee -a "$LOG"
  fi
  return $rc
}

# ---- PHASE 0: paired baseline (generic + L1 on s4deepx, 184000+196608) ----
run_p3 P0 "$P_L1" "184000,196608" 's4deepx_(gen|l1)$' 5 "phase0_generic_L1_s4deepx" \
  || { say "PHASE0 baseline FAILED - aborting (harness, not variant)"; exit 1; }

# ---- PHASE 1: U4 oracle at 8192 (full P3-fp8 matrix, incl. swap control) ----
run_p3 P1_oracle_8192 "$P_U4" "8192" '.*' 1 "U4_oracle_8192_fullP3" \
  || { say "U4 oracle FAILED at 8192 - variant discarded per spec (no measurement)"; exit 2; }

# ---- PHASE 1: U4 s4deepx paired measurement, 184000+196608 ----
run_p3 P1 "$P_U4" "184000,196608" 's4deepx_l1$' 5 "U4_s4deepx" \
  || { say "U4 measurement FAILED"; exit 2; }

# ---- PHASE 0 repeat (bracket) ----
run_p3 P0b "$P_L1" "184000,196608" 's4deepx_(gen|l1)$' 5 "phase0_generic_L1_s4deepx_repeat"

say "p0p1 done: $OUTROOT"
