#!/usr/bin/env bash
# run_l1p3.sh - GATE B+C: L1 qualification matrix + non-dead-condition variant.
#
# usage: run_l1p3.sh <mode>
#   dry      generate P3 fixtures (all 4 depths) + run the 8192 matrix
#            (41 cases) - cheap end-to-end validation of the pipeline:
#            module build, oracle (incl. the sp>=s_eff fix), per-row paged
#            fixtures, entry gates, layer-5 arenas
#   main     run the 184000 / 196608 / 196607 matrix (122 cases)
#   variant  build the L1 non-dead-condition program and run its _l1 cells
#            at 8192 / 184000 / 196608 (56 cases)
#
# Every run is oracle-gated and carries per-case entry gates (measure_span:
# *_l1 requires the L1 kernel, *_gen requires the generic and the _gl{L>1}
# controls additionally forbid L1). Each run stops production for a quiet
# card and restores it in a finally block.
set -euo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation/variants
FIX=[user-home]/c2/fixtures-p3-fp8
BASE=[user-home]/c2/programs/llm.fp8.loom
TS=$(date +%Y%m%d-%H%M%S)
OUT=[user-home]/c2/results/l1p3-$TS
mkdir -p "$OUT"
say() { echo "[l1p3] $(date +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }
MODE=${1:?usage: run_l1p3.sh <dry|main|variant>}

gen_fixtures() {
  say "fixtures -> $FIX (fp8, P3, 8192,184000,196608,196607)"
  if ! C25_P3=1 C25_KV=fp8 C25_DEPTHS=8192,184000,196608,196607 \
      python3 "$SCR/fixtures25.py" "$FIX" > "$OUT/fixtures.log" 2>&1; then
    say "FIXTURE GENERATION FAILED - see $OUT/fixtures.log"
    tail -5 "$OUT/fixtures.log" | tee -a "$OUT/driver.log"
    return 1
  fi
  say "fixtures: $(du -sh "$FIX" | cut -f1) in $FIX"
}

case "$MODE" in
dry)
  gen_fixtures || exit 1
  say "DRY: 8192 matrix (41 cases)"
  python3 "$SCR/measure_span.py" --program "$AB/prog_L1.loom" \
    --fixtures "$FIX" --out "$OUT/dry8192" --p3 --depths 8192 \
    --replays 5 --expect-dtype fp8 --variant "L1_p3_dry8192" \
    2>&1 | tee -a "$OUT/driver.log"
  ;;
main)
  say "MAIN: 184000,196608,196607 matrix (122 cases)"
  python3 "$SCR/measure_span.py" --program "$AB/prog_L1.loom" \
    --fixtures "$FIX" --out "$OUT/main" --p3 --depths 184000,196608,196607 \
    --replays 5 --expect-dtype fp8 --variant "L1_p3_matrix" \
    2>&1 | tee -a "$OUT/driver.log"
  ;;
variant)
  say "building L1 non-dead-condition program"
  python3 "$SCR/make_l1_nondead.py" prog "$BASE" "$SCR/bodies/L1_nondead.loom" \
    "$OUT/prog_L1ND.loom" | tee -a "$OUT/driver.log"
  say "VARIANT: _l1 cells only, 8192,184000,196608 (56 cases)"
  python3 "$SCR/measure_span.py" --program "$OUT/prog_L1ND.loom" \
    --fixtures "$FIX" --out "$OUT/variant" --p3 --depths 8192,184000,196608 \
    --replays 5 --expect-dtype fp8 --variant "L1_nondead" --case-filter "_l1$" \
    2>&1 | tee -a "$OUT/driver.log"
  ;;
*)
  echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
RC=${PIPESTATUS[0]}
say "mode=$MODE rc=$RC out=$OUT"
exit "$RC"
