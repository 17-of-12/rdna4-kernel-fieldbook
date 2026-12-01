#!/usr/bin/env bash
# FINAL CONSOLIDATION driver (task 1): the combined winner (U4 + C=256)
# measured against generic and L1, paired in ONE session.
#
# Variants (one axis each; s256 is the single place where the two
# demonstrated changes - the U4 far-path unroll and the split-count
# increase - meet):
#   base : ablation/variants/prog_L1.loom (the production program + the
#          L1 kernel), C=64. Carries BOTH entries of the comparison:
#          *_gen cells launch the production generic kernel, *_l1 cells
#          launch the shipped L1 specialization. Identical fixtures, so
#          every cell is like-for-like (the section-20/21 method).
#   U4   : variants_u4/prog_L1_U4.loom (s64), the previous best - the U4
#          four-key far-path unroll, shipped split count.
#   s256 : variants_s256/prog_L1_U4_s256.loom - the U4 body at C=256
#          (make_splits.py, count-asserted on grid, views, s_eff caps,
#          dead-split assumptions, combine reduction, scratch budget)
#          with refs/checks regenerated for C=256.
#
#   Only the _l1 cells are timed for U4 and s256: their generic kernels
#   are not the production kernel (s256's is re-parameterized for C), so
#   the production generic is measured once, from the base program.
#
# PAIRING (METHODOLOGY: paired baselines, same session, state the
# denominator): one OUTROOT, order
#     base_A  -> U4_A -> s256 -> U4_B -> base_B
# s256 is bracketed by U4 (A before, B after) and by base (A before, B
# after); U4 is bracketed by base on both ends; base is re-measured at
# both ends, so in-session drift is bounded on every reported ratio and
# both brackets are reported.
#
# CELLS (5 device replays each, every replay oracle-gated at atol/rtol
# 0.005, per-case entry gates fail-closed):
#   four-deep : p3_{184000,196608}_s4deepx_{gen|l1}
#   one-deep  : p3_184000_pos183999_{gen|l1}, p3_196608_pos196607_{gen|l1}
#
# CONTEXT EVICTION NOTE (hard rule, checked per run from /v1/sessions):
# the 4x192k card holds one idle completed session (48 resident tokens)
# from a prior smoke request; stopping evicts it. Re-prefill of 48 tokens
# is trivial. Recorded in driver.log before every run.
set -uo pipefail
SCR=[user-home]/c2/scratch
P_BASE=[user-home]/c2/ablation/variants/prog_L1.loom
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
P_S256=[user-home]/c2/variants_s256/prog_L1_U4_s256.loom
FIX64=[user-home]/c2/fixtures-p3-fp8
FIX256=[user-home]/c2/fixtures-p3-fp8-s256
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/final-consolidation-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[final] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
BASE_FILTER='s4deepx_(gen|l1)$|_pos183999_(gen|l1)$|_pos196607_(gen|l1)$'
L1_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

for p in "$P_BASE" "$P_U4" "$P_S256"; do
  [ -f "$p" ] || { say "MISSING program: $p"; exit 1; }
done
for f in "$FIX64" "$FIX256"; do
  [ -d "$f" ] || { say "MISSING fixtures: $f"; exit 1; }
done

# Bind provenance: program + fixture shas at driver start.
sha256sum "$P_BASE" "$P_U4" "$P_S256" >> "$LOG"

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

# run_fin outname prog splits fix filter replays label
run_fin() {
  local outname=$1 prog=$2 C=$3 fix=$4 filter=$5 replays=$6 label=$7
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, C=$C, prog $(basename "$prog")) start ==="
  sessions_note "$outname"
  C25_SPLITS=$C python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$fix" --out "$out" --depths "184000,196608" --p3 \
      --case-filter "$filter" --replays "$replays" \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[final]   /' | tee -a "$LOG"
  fi
  return $rc
}

base_measure() {  # base_measure name
  run_fin "$1" "$P_BASE" 64 "$FIX64" "$BASE_FILTER" 5 "final_base_generic+L1_$1"
}
u4_measure() {  # u4_measure name
  run_fin "$1" "$P_U4" 64 "$FIX64" "$L1_FILTER" 5 "final_U4_s64_$1"
}

FAILED=""

base_measure base_A || { say "base A FAILED - aborting (harness, not variant)"; exit 1; }
u4_measure U4_A || { say "U4_A FAILED - aborting (harness, not variant)"; exit 1; }
run_fin s256 "$P_S256" 256 "$FIX256" "$L1_FILTER" 5 "final_s256_combined" \
  || FAILED="$FAILED s256"
u4_measure U4_B || FAILED="$FAILED U4_B"
base_measure base_B || FAILED="$FAILED base_B"

if [ -n "$FAILED" ]; then
  say "final-consolidation done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "final-consolidation done: $OUTROOT"
