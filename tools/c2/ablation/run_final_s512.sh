#!/usr/bin/env bash
# FINAL CONSOLIDATION driver (task 2): the C=512 split-count probe,
# same discipline as the 128 and 256 steps.
#
# s512 = a complete re-parameterized program (make_splits.py,
# count-asserted: grid, views, s_eff caps, dead-split assumptions,
# combine reduction, scratch budget all agree on C=512) with refs and
# checks regenerated for C=512 (make_p3subsets.py C25_SPLITS=512).
#
# GATE (mandatory before believing any speedup): full P3-fp8 matrix at
# 8192 (all cells incl. the _swap_ negative control, which must FAIL the
# oracle; the shallow pos cells are the dead-split shapes - at C=512 a
# wrong geometry shows up as garbage there) for s512, 1 replay, before
# any measurement. If the gate fails, s512 is discarded (no measurement),
# per the phase-3/4 rule.
#
# PAIRING (METHODOLOGY): s256 (the current best, the combined winner) is
# re-measured bracketing s512 in the same session. Ratios are
# s512 / bracketing s256, both brackets reported.
#
# CELLS: one-deep (pos{ctx-1}_l1) and four-deep (s4deepx_l1) at
# 184000 and 196608, 5 replays each.
#
# SCRATCH / ADMISSION (do_scratch, decode, per token = 12480*C B):
#   C=512: 6389760 B/tok  97.50 MiB per t=16 launch
# Pool arithmetic (28 GiB elastic pool = 917,504 tokens @ 32 KiB/token):
#   4x196K resident KV = 4 x 196,608 = 786,432 tokens (24.0 GiB)
#   s512 scratch       = 102,236,160 B = 3,120 tokens (97.50 MiB)
#   total              = 789,552 tokens <= 917,504  -> ADMITS, with
#   127,952 tokens (3.96 GiB) headroom. The C=512 scratch delta over the
#   shipped C=64 is 85.31 MiB per launch (2,637 tokens) - 2.12% of the
#   post-4x196K pool.
#
# CONTEXT EVICTION NOTE (required by the hard rule before using
# --allow-context-eviction): recorded per run below from /v1/sessions.
set -uo pipefail
SCR=[user-home]/c2/scratch
P_S256=[user-home]/c2/variants_s256/prog_L1_U4_s256.loom
P_S512=[user-home]/c2/variants_s512/prog_L1_U4_s512.loom
FIX256=[user-home]/c2/fixtures-p3-fp8-s256
FIX512=[user-home]/c2/fixtures-p3-fp8-s512
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/final-s512-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[s512] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
MEAS_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

for p in "$P_S256" "$P_S512"; do
  [ -f "$p" ] || { say "MISSING program: $p"; exit 1; }
done
for f in "$FIX256" "$FIX512"; do
  [ -d "$f" ] || { say "MISSING fixtures: $f"; exit 1; }
done
# s512 fixture set must be complete before the driver starts.
[ -f "$FIX512/p3_196608_s4deepx_po.npy" ] \
  || { say "s512 fixtures incomplete (waiting for generator)"; exit 1; }

# Bind provenance: program + fixture shas at driver start.
sha256sum "$P_S256" "$P_S512" >> "$LOG"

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

# run_s512 outname prog splits fix depths filter replays label
run_s512() {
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
    tail -12 "$out/driver.log" | sed 's/^/[s512]   /' | tee -a "$LOG"
  fi
  return $rc
}

s256_measure() {  # s256_measure name
  run_s512 "$1" "$P_S256" 256 "$FIX256" "184000,196608" "$MEAS_FILTER" 5 "final_s256_bracket_$1"
}

FAILED=""

s256_measure S256a || { say "s256 bracket A FAILED - aborting (harness, not variant)"; exit 1; }
if run_s512 "s512_oracle_8192" "$P_S512" 512 "$FIX512" "8192" '.*' 1 "s512_oracle_8192_fullP3"; then
  run_s512 "s512" "$P_S512" 512 "$FIX512" "184000,196608" "$MEAS_FILTER" 5 "s512_s4deepx+onedeep" \
    || FAILED="$FAILED s512"
else
  say "s512 oracle FAILED at 8192 - s512 discarded per spec (no measurement)"
  FAILED="$FAILED s512-oracle"
fi
s256_measure S256b || FAILED="$FAILED S256b"

if [ -n "$FAILED" ]; then
  say "final-s512 done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "final-s512 done: $OUTROOT"
