#!/usr/bin/env bash
# PHASE 2 driver for the reviewer's accumulator experiments (runs on [gpu-host]).
#
# A4: independent four-accumulator far path (step-1 loop, 4 parallel
#   online-softmax triples routed by j mod 4, pairwise merge at end).
# U4-A4: union of U4 (four-key within-page unroll) and A4 (independent
#   accumulators): full pages take the unrolled U loop with 4 triples;
#   partial pages take A4's step-1 loop; both end-merge.
#
# PAIRING (METHODOLOGY: paired baselines, same session, state the
# denominator): each variant block is bracketed by a fresh L1 s4deepx
# baseline in the SAME session. Denominators reported are the bracketing
# baselines, not cross-session numbers. The prior session's U4 (4,987.6 us
# at 196,608 vs L1 6,663 us) is reference only.
#
# Correctness: full P3-fp8 matrix at 8192 (50 cells incl. the _swap_
# negative control, which must fail the oracle) gates each variant before
# any measurement. Tolerance atol/rtol 0.005 - A4/U4-A4 reassociate the
# far accumulation, so they are NOT bit-identical to L1; the oracle checks
# against the fp32 reference.
#
# CONTEXT EVICTION NOTE (required by the task's hard rule before using
# --allow-context-eviction): recorded per run below from /v1/sessions.
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX=[user-home]/c2/fixtures-p3-fp8
P_L1=$AB/variants/prog_L1.loom
P_A4=[user-home]/c2/variants_a4/prog_L1_A4.loom
P_U4A4=[user-home]/c2/variants_u4a4/prog_L1_U4A4.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/phase2-a4-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p2] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }

# Bind provenance: program shas at driver start.
sha256sum "$P_L1" "$P_A4" "$P_U4A4" >> "$LOG"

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
    tail -12 "$out/driver.log" | sed 's/^/[p2]   /' | tee -a "$LOG"
  fi
  return $rc
}

# ---- bracketing baseline 1 (L1, same session) ----
run_p3 P2base "$P_L1" "184000,196608" 's4deepx_(gen|l1)$' 5 "phase2_baseline_L1_a" \
  || { say "baseline A FAILED - aborting (harness, not variant)"; exit 1; }

# ---- A4: oracle gate, then paired measurement ----
run_p3 A4_oracle_8192 "$P_A4" "8192" '.*' 1 "A4_oracle_8192_fullP3" \
  || { say "A4 oracle FAILED at 8192 - A4 discarded per spec (no measurement)"; exit 2; }

run_p3 A4 "$P_A4" "184000,196608" 's4deepx_l1$' 5 "A4_s4deepx" \
  || { say "A4 measurement FAILED"; exit 2; }

# ---- bracketing baseline 2 ----
run_p3 P2baseB "$P_L1" "184000,196608" 's4deepx_(gen|l1)$' 5 "phase2_baseline_L1_b"

# ---- U4-A4: oracle gate, then paired measurement ----
run_p3 U4A4_oracle_8192 "$P_U4A4" "8192" '.*' 1 "U4A4_oracle_8192_fullP3" \
  || { say "U4A4 oracle FAILED at 8192 - U4A4 discarded per spec (no measurement)"; exit 3; }

run_p3 U4A4 "$P_U4A4" "184000,196608" 's4deepx_l1$' 5 "U4A4_s4deepx" \
  || { say "U4A4 measurement FAILED"; exit 3; }

# ---- bracketing baseline 3 ----
run_p3 P2baseC "$P_L1" "184000,196608" 's4deepx_(gen|l1)$' 5 "phase2_baseline_L1_c"

say "phase2 done: $OUTROOT"
