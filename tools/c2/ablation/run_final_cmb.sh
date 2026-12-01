#!/usr/bin/env bash
# FINAL CONSOLIDATION driver (task 3): per-launch combine-kernel time at
# C=64 vs C=256 - the split-count-dependent overhead that is NOT in the
# split-kernel numbers (combine reads C partials per (token, head); at
# C=256 it reads 4x the partials of C=64).
#
# The c25_cmb case launches g_ink_attn_combine at t=16: one (token, head)
# per 32-lane workgroup, grid (16, 24), pos 8176..8191 with live=1, so
# s_eff = min((pos+8)//8, C) = C in EVERY variant: the ONLY axis between
# the two runs is the split count. Fixtures (make_cmb.py, fresh seeded
# RNG, refs computed from the same draw): random pm/pl/po/sinks/gate at
# the C shape; the oracle gate (per-code-byte max_distance 1 + meta
# atol/rtol) applies UNRELAXED in the non-diagnostic runs. If a sample
# fails the code gate (a 1-ulp rounding-boundary flip), the run is
# re-tagged diagnostic (expectations stripped, timing only) and labelled
# as such.
#
# PAIRING: cmb64 and cmb256 are measured back-to-back in ONE session
# (one OUTROOT); no other measurement runs between them.
#
# Programs:
#   cmb64  : production program prog_L1.loom (shipped C=64 combine kernel)
#   cmb256 : s256 program (make_splits.py re-parameterizes g_ink_attn_combine
#            for C=256: s_eff cap, reduction range, pm/pl/po views)
#
# CONTEXT EVICTION NOTE (hard rule): the 4x192k card holds one idle
# completed session (48 resident tokens); stopping evicts it. Recorded
# by measure_span's own fail-closed pre-stop check, per run.
set -uo pipefail
SCR=[user-home]/c2/scratch
P_BASE=[user-home]/c2/ablation/variants/prog_L1.loom
P_S256=[user-home]/c2/variants_s256/prog_L1_U4_s256.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/final-cmb-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[cmb] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }

# 1) combine fixtures at both split counts (fresh seeded RNG, refs from
#    the same draw). CPU-only; does not touch the card.
say "building cmb fixtures (C=64, C=256)"
python3 "$SCR/make_cmb.py" "$OUTROOT/cmb64_fix" cmb 64 || exit 1
python3 "$SCR/make_cmb.py" "$OUTROOT/cmb256_fix" cmb 256 || exit 1

# Bind provenance.
sha256sum "$P_BASE" "$P_S256" >> "$LOG"

# run_cmb outname prog splits fixdir label
run_cmb() {
  local outname=$1 prog=$2 C=$3 fix=$4 label=$5
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, C=$C, prog $(basename "$prog")) start ==="
  C25_SPLITS=$C python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$fix" --out "$out" --depths "8192" \
      --cases cmb --replays 5 \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[cmb]   /' | tee -a "$LOG"
  fi
  return $rc
}

FAILED=""
run_cmb cmb64  "$P_BASE"  64  "$OUTROOT/cmb64_fix"  "final_cmb_C64_production"  || FAILED="$FAILED cmb64"
run_cmb cmb256 "$P_S256" 256 "$OUTROOT/cmb256_fix" "final_cmb_C256_s256"       || FAILED="$FAILED cmb256"

if [ -n "$FAILED" ]; then
  say "final-cmb done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "final-cmb done: $OUTROOT"
