#!/usr/bin/env bash
# Phase 1 ablation driver (runs on [gpu-host]): A, B, C, D, E, A-repeat.
# All runs: 184000 depth, length 1, 5 replays, quiet card, same fixture set,
# through the gated measure_span.py (lock, drain, stop/restore, completion probe).
# B/C/D run with --diagnostic (correctness gate relaxed; outputs labelled
# diagnostic=true). A/E and the A repeat must pass the full gate.
# Order interleaves the baseline twice to bracket the B-E block.
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX=[user-home]/c2/scratch/fixtures-l2-fp8
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/ablation-p1-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p1] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }

run_variant() {
  # $1 out dir name, $2 program variant letter, $3 label, $4 extra flags
  local outname=$1 prog=$2 lab=$3 extra=$4
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  [ -f "$AB/variants/prog_$prog.loom" ] || { say "$outname: missing prog_$prog.loom"; return 2; }
  say "=== $outname ($lab, prog $prog) start ==="
  python3 "$SCR/measure_span.py" --program "$AB/variants/prog_$prog.loom" \
      --fixtures "$FIX" --out "$out" --depths 184000 --lengths 1 --replays 5 \
      --expect-dtype fp8 --variant "$lab" $extra > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -8 "$out/driver.log" | sed 's/^/[p1]   /' | tee -a "$LOG"
  fi
  return $rc
}

run_variant A1 A A_baseline_fp8 "" || { say "BASELINE FAILED: aborting (harness, not variant)"; exit 1; }
run_variant B  B B_nosoftmax     --diagnostic
run_variant C  C C_nodot         --diagnostic
run_variant D  D D_synload       --diagnostic
run_variant E  E E_prefetch      ""
run_variant A2 A A_baseline_fp8_repeat ""
say "phase1 done: $OUTROOT"
