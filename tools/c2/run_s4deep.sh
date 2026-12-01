#!/usr/bin/env bash
# run_s4deep.sh - FOUR-DEEP production-shape measurement for g_ink_attn_split_span_l1.
#
# The published "13-17% at production shape" came from the s4/s4p cells, whose
# starts are [0, 16, ctx-17, ctx-1] - a MIXED-depth workload (2 of 4 spans
# shallow) with all four rows copied from the same arena (a kernel reading the
# wrong row's KV would still match the oracle). This run fixes both:
#
#   (a) s4 / s4p      mixed-depth, kept for continuity with published numbers
#   (b) s4deep        all four spans at ctx-1 (identity map)
#       s4deepd       four DISTINCT positions in the final 16-position page
#       s4deepp       s4deep over the per-row paged pool (production shape)
#   (c) s4deepx       row-isolation: per-row independent K/V (own sub-pool
#                     values, own q/r rows), own oracle per row
#   (d) pos{ctx-1}    one-span deep reference
#   + s4deepx_swap_l1 NEGATIVE CONTROL: rows 0/1 page maps swapped vs the
#     oracle - the oracle MUST fail; a pass means the isolation is not tested.
#
# usage: run_s4deep.sh <addfix|dry|main>
#   addfix   generate the all-deep family fixtures into the existing P3 fp8
#            fixture dir (incremental: existing files untouched, byte-identical)
#   dry      8192 end-to-end validation of the new cases (9, incl. the swap
#            negative control) - cheap pipeline check before the long run
#   main     184000 + 196608, 5 replays, both kernels per case, then package
#            the P1-6 evidence bundle
#
# Every timing case is oracle-gated with per-case entry gates (measure_span:
# *_l1 requires g_ink_attn_split_span_l1, *_gen requires the generic; the
# triple binding compile+benchmark+profile is enforced per replay). Each run
# drains, stops and restores production (measure_span finally-block).
set -euo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation/variants
FIX=[user-home]/c2/fixtures-p3-fp8
# A single run id shared by every phase. With a fresh timestamp per invocation, `main`
# picked a new OUT and then tried to package a dry8192 directory it had never created;
# package_evidence skipped the missing dir and still exited 0.
# A fresh timestamp per invocation still breaks multi-phase packaging: exporting only
# reaches child processes, so a separate `dry` then `main` invocations get different
# ids. `all` runs both in one process; standalone phases must be given the id.
HAVE_RUN_ID=${S4DEEP_RUN_ID:+1}      # did the CALLER supply one, before we default it?
TS=${S4DEEP_RUN_ID:-$(date +%Y%m%d-%H%M%S)}
export S4DEEP_RUN_ID="$TS"
OUT=[user-home]/c2/results/s4deep-$TS
mkdir -p "$OUT"
say() { echo "[s4deep] $(date +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }
MODE=${1:?usage: run_s4deep.sh <addfix|dry|main|all>}
case "$MODE" in
  main)
    # HAVE_RUN_ID was captured BEFORE we exported our own default, so it reflects
    # only what the caller (or a parent `all`) supplied.
    if [ -z "${HAVE_RUN_ID:-}" ]; then
      echo "[s4deep] ERROR: $MODE packages the dry run too, so it must share its run id." >&2
      echo "          Run one of:" >&2
      echo "            S4DEEP_RUN_ID=$TS $0 $MODE" >&2
      echo "            $0 all              (runs dry then main with one id)" >&2
      exit 64
    fi ;;
all)
  # one id, both phases, one packaged bundle - the only mode that guarantees it
  say "ALL: dry -> main under run id $TS"
  "$0" dry
  "$0" main
  ;;
esac

CASES_8192="p3_8192_s4deep_l1,p3_8192_s4deep_gen,p3_8192_s4deepd_l1,p3_8192_s4deepd_gen,p3_8192_s4deepp_l1,p3_8192_s4deepp_gen,p3_8192_s4deepx_l1,p3_8192_s4deepx_gen,p3_8192_s4deepx_swap_l1"

cases_for() {  # $1 = depth
  local d=$1
  local last=$((d - 1))
  echo "p3_${d}_s4_l1,p3_${d}_s4_gen,p3_${d}_s4p_l1,p3_${d}_s4p_gen,p3_${d}_s4deep_l1,p3_${d}_s4deep_gen,p3_${d}_s4deepd_l1,p3_${d}_s4deepd_gen,p3_${d}_s4deepp_l1,p3_${d}_s4deepp_gen,p3_${d}_s4deepx_l1,p3_${d}_s4deepx_gen,p3_${d}_s4deepx_swap_l1,p3_${d}_pos${last}_l1,p3_${d}_pos${last}_gen"
}

case "$MODE" in
addfix)
  say "fixtures (incremental) -> $FIX for 8192,184000,196608"
  python3 "$SCR/add_s4deep.py" "$FIX" 8192,184000,196608 2>&1 | tee -a "$OUT/driver.log"
  say "addfix done"
  ;;
dry)
  say "DRY: 8192 new-family cases (9, incl. swap negative control)"
  python3 "$SCR/measure_span.py" --program "$AB/prog_L1.loom" \
    --fixtures "$FIX" --out "$OUT/dry8192" --p3 --depths 8192 \
    --replays 5 --expect-dtype fp8 --variant "s4deep_dry8192" \
    --cases "$CASES_8192" 2>&1 | tee -a "$OUT/driver.log"
  ;;
main)
  say "MAIN: 184000,196608 production-shape families (30 cases, 5 replays)"
  python3 "$SCR/measure_span.py" --program "$AB/prog_L1.loom" \
    --fixtures "$FIX" --out "$OUT/main" --p3 --depths 184000,196608 \
    --replays 5 --expect-dtype fp8 --variant "s4deep_main" \
    --cases "$(cases_for 184000),$(cases_for 196608)" 2>&1 | tee -a "$OUT/driver.log"
  say "evidence bundle (P1-6) -> $OUT/evidence"
  python3 "$SCR/package_evidence.py" "$OUT/evidence" "s4deep-$TS" \
    "$OUT/dry8192" "$OUT/main" 2>&1 | tee -a "$OUT/driver.log"
  ;;
*)
  echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
RC=${PIPESTATUS[0]}
say "mode=$MODE rc=$RC out=$OUT"
exit "$RC"
