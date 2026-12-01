#!/usr/bin/env bash
# PHASE 3 driver, part D: near/far traversal split (UF) on U4.
#
# UF = the U4 L1 kernel with the per-page near/far CLASSIFICATION replaced
# by two EXPLICIT RANGES over the same page grid (make_unroll.py farnear,
# count-asserted):
#   far  = [st_pos, far_end)          all keys with pos_0 - k >= 1024
#         -> U4's full-partial dispatch VERBATIM (no causal test, no
#            rel-bias load, no page classification, no distance computation)
#   near = [near_start, en_pos)       keys with dist < 1024
#         -> U4's near per-key loop VERBATIM (causal test + rel-bias kept
#            exactly as-is; the dispatch and its far branch are dropped)
#   far_ok     = st_pos + 1024 <= pos_0
#   far_end    = min(en_pos, pos_0 - 1023)   (st_pos otherwise)
#   near_start = max(st_pos, pos_0 - 1023)   (st_pos otherwise)
# The near loop seeds its accumulator with the far loop's (m, l, a), so the
# result must be bit-for-bit the same (m, l, a) as U4's single page loop
# (associativity order preserved: far keys first, ascending; then near keys
# ascending - the same order U4's page walk visits them).
#
# Everything else is the SHIPPED C=64: U4 program as base, original
# fixtures-p3-fp8 (C=64 refs), gen_checks25 defaults. The only axis is the
# traversal restructure.
#
# GATE: full P3-fp8 matrix at 8192 (50 cells incl. the _swap_ negative
# control, which must fail the oracle) before any measurement.
#
# PAIRING: the U4 s64 control is re-measured before AND after UF in the
# same session (brackets U4e / U4f); ratios are UF / bracketing U4, both
# reported (in-session L1 drift is ~10%).
#
# CELLS: one-deep (pos{ctx-1}_l1) and four-deep (s4deepx_l1) at 184000 and
# 196608, 5 replays each.
#
# CONTEXT EVICTION NOTE: recorded per run below from /v1/sessions, with a
# wait-for-ready retry (the note fires right after the previous block's
# measure_span restore, while the model may still be loading; measure_span
# itself polls /v1/status until ready, so the oracle is never affected).
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX64=[user-home]/c2/fixtures-p3-fp8
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
P_UF=[user-home]/c2/variants_u4/prog_L1_UF.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/phase3-farnear-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p3d] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
MEAS_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

[ -f "$P_UF" ] || { echo "MISSING $P_UF"; exit 1; }
[ -d "$FIX64" ] || { echo "MISSING $FIX64"; exit 1; }

sha256sum "$P_U4" "$P_UF" >> "$LOG"

sessions_note() {
  local s="" i
  for i in $(seq 1 60); do
    s=$(curl -s -m 5 -H "X-Loom-Model: inkling-fp8-4x192k" http://127.0.0.1:8402/v1/sessions \
        | python3 -c "
import json,sys
try: d = json.load(sys.stdin)
except Exception: sys.exit(1)
res = [x for x in d['data'] if x.get('resident_tokens') or x.get('request')]
print(f\"held={d['held_requests']} resident_sessions={len(res)} tokens={sum(x.get('resident_tokens',0) for x in res)} in_flight={sum(1 for x in res if x.get('request'))}\"" 2>/dev/null) && break
    sleep 3
  done
  say "sessions before $1 (wait ${i}x3s): ${s:-unreadable}"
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
    tail -12 "$out/driver.log" | sed 's/^/[p3d]   /' | tee -a "$LOG"
  fi
  return $rc
}

u4_measure() {  # u4_measure name
  run_p3 "$1" "$P_U4" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "phase3d_U4_s64_$1"
}

FAILED=""

# ---- U4 s64 control (bracket before) ----
u4_measure U4e || { say "U4 control E FAILED - aborting (harness, not variant)"; exit 1; }

# ---- oracle gate: full 8192 matrix (1 replay) ----
if run_p3 "UF_oracle_8192" "$P_UF" 64 "$FIX64" "8192" '.*' 1 "UF_oracle_8192_fullP3"; then
  # ---- paired measurement (5 replays) ----
  run_p3 "UF" "$P_UF" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "UF_s4deepx+onedeep" \
    || FAILED="$FAILED UF"
else
  say "UF oracle FAILED at 8192 - UF discarded per spec (no measurement)"
  FAILED="$FAILED UF"
fi

# ---- bracketing control after the variant ----
u4_measure U4f || FAILED="$FAILED U4f"

if [ -n "$FAILED" ]; then
  say "phase3d done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "phase3d done: $OUTROOT"
