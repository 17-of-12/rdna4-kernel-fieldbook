#!/usr/bin/env bash
# PHASE 4 driver: (E) split-count probe C=256, (F) LDS K/V sharing across the
# three GQA waves (LDS-16 whole-page, LDS-4 four-position), both on U4.
#
# E is an extension of the phase-3 sweep (32/64/96/128 had not turned):
#   s256 = full re-parameterized program (make_splits.py, count-asserted:
#   grid, views, s_eff caps, dead-split assumptions, combine reduction,
#   scratch budget all agree on C=256) paired against s128 (the current
#   best) AND U4 s64, re-measured bracketing in the SAME session.
#
# F is the reviewer's last ranked experiment: the launch is
# workgroups(spans, 8 KV heads, C) x (96,1,1) = 3 waves x 32 lanes, all
# three waves serving the SAME KV head, so all three currently load the
# same K/V bytes. Both variants stage K/V through workgroup LDS
# (buffer.alloca<workgroup>, 4 KiB) so the loads are issued once per
# workgroup and every wave reads the page from LDS:
#   LDS-16: stage the whole 16-position page, one barrier in / one out
#           per page (~180 pages per split at 184K/C=64).
#   LDS-4:  stage 4 positions at a time (1 KiB), 4 groups per page,
#           8 barriers per page - more barriers, less per-stage latency.
#   The U4 arithmetic (near causal test + rel-bias, 4-key far unroll,
#   near/far dispatch) is byte-for-byte unchanged; only the K/V source
#   moved from global to LDS. C stays 64 (never combined with a split
#   change).
#
# GATE (mandatory before believing any speedup): full P3-fp8 matrix at
# 8192 (all cells incl. the _swap_ negative control, which must FAIL the
# oracle; the shallow pos cells are the dead-split shapes) for each
# variant, 1 replay, before any measurement. Tolerance atol/rtol 0.005.
#
# PAIRING (METHODOLOGY): every variant is bracketed by re-measuring its
# control (s128 for s256; U4 s64 for the LDS variants) before and after,
# in the same session. Ratios are variant / bracketing control, both
# brackets reported.
#
# CELLS: one-deep (pos{ctx-1}_l1) and four-deep (s4deepx_l1) at
# 184000 and 196608, 5 replays each.
#
# SCRATCH / ADMISSION (do_scratch, decode, per token = 12480*C B):
#   C=64:  798720 B/tok   12.19 MiB per t=16 launch   (shipped)
#   C=128: 1597440 B/tok  24.38 MiB per t=16 launch
#   C=256: 3194880 B/tok  48.75 MiB per t=16 launch
# Pool arithmetic (28 GiB elastic pool = 917,504 tokens @ 32 KiB/token):
#   4x196K resident KV = 4 x 196,608 = 786,432 tokens (24.0 GiB)
#   s256 scratch       = 51,118,080 B = 1,560 tokens (48.75 MiB)
#   total              = 787,992 tokens <= 917,504  -> ADMITS, with
#   129,512 tokens (4.19 GiB) headroom. The C=256 scratch delta over the
#   shipped C=64 is 36.56 MiB per launch (1,167 tokens) - 0.89% of the
#   post-4x196K headroom.
#
# CONTEXT EVICTION NOTE (required by the hard rule before using
# --allow-context-eviction): recorded per run below from /v1/sessions.
set -uo pipefail
SCR=[user-home]/c2/scratch
AB=[user-home]/c2/ablation
FIX64=[user-home]/c2/fixtures-p3-fp8
P_U4=[user-home]/c2/variants_u4/prog_L1_U4.loom
P_S128=[user-home]/c2/variants_s128/prog_L1_U4_s128.loom
P_S256=[user-home]/c2/variants_s256/prog_L1_U4_s256.loom
P_LDS16=[user-home]/c2/variants_lds16/prog_L1_U4_LDS16.loom
P_LDS4=[user-home]/c2/variants_lds4/prog_L1_U4_LDS4.loom
TS=$(date +%Y%m%d-%H%M%S)
OUTROOT=[user-home]/c2/results/phase4-lds-s256-$TS
mkdir -p "$OUTROOT"
LOG=$OUTROOT/driver.log
say() { echo "[p4] $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
MEAS_FILTER='s4deepx_l1$|_pos183999_l1$|_pos196607_l1$'

for p in "$P_U4" "$P_S128" "$P_S256" "$P_LDS16" "$P_LDS4"; do
  [ -f "$p" ] || { say "MISSING program: $p"; exit 1; }
done
for f in "$FIX64" "$FIX64-s128" "[user-home]/c2/fixtures-p3-fp8-s256"; do
  [ -d "$f" ] || { say "MISSING fixtures: $f"; exit 1; }
done
# s256 fixture set must be complete before the driver starts.
[ -f "[user-home]/c2/fixtures-p3-fp8-s256/p3_196608_s4deepx_po.npy" ] \
  || { say "s256 fixtures incomplete (waiting for generator)"; exit 1; }

# Bind provenance: program + fixture shas at driver start.
sha256sum "$P_U4" "$P_S128" "$P_S256" "$P_LDS16" "$P_LDS4" >> "$LOG"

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

# run_p4 outname prog splits fix depths filter replays label
run_p4() {
  local outname=$1 prog=$2 C=$3 fix=$4 depths=$5 filter=$6 replays=$7 label=$8
  local out=$OUTROOT/$outname
  mkdir -p "$out"
  say "=== $outname ($label, C=$C, prog $(basename "$prog"), $depths) start ==="
  sessions_note "$outname"
  C25_SPLITS=$C timeout 1800 python3 "$SCR/measure_span.py" --program "$prog" \
      --fixtures "$fix" --out "$out" --depths "$depths" --p3 \
      --case-filter "$filter" --replays "$replays" \
      --expect-dtype fp8 --variant "$label" \
      --allow-context-eviction > "$out/driver.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "$outname: OK"
  else
    say "$outname: rc=$rc"
    tail -12 "$out/driver.log" | sed 's/^/[p4]   /' | tee -a "$LOG"
  fi
  return $rc
}

u4_measure() {  # u4_measure name
  run_p4 "$1" "$P_U4" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "phase4_U4_s64_$1"
}
s128_measure() {  # s128_measure name
  run_p4 "$1" "$P_S128" 128 "$FIX64-s128" "184000,196608" "$MEAS_FILTER" 5 "phase4_s128_$1"
}

FAILED=""

# ================= PHASE E: C=256 probe =================
say "##### PHASE E: split 256 probe (paired against s128, U4 s64 anchor) #####"
u4_measure U4a || { say "U4 anchor A FAILED - aborting (harness, not variant)"; exit 1; }
s128_measure S128a || { say "s128 bracket A FAILED - aborting (harness, not variant)"; exit 1; }
if run_p4 "s256_oracle_8192" "$P_S256" 256 "[user-home]/c2/fixtures-p3-fp8-s256" \
    "8192" '.*' 1 "s256_oracle_8192_fullP3"; then
  run_p4 "s256" "$P_S256" 256 "[user-home]/c2/fixtures-p3-fp8-s256" \
    "184000,196608" "$MEAS_FILTER" 5 "s256_s4deepx+onedeep" || FAILED="$FAILED s256"
else
  say "s256 oracle FAILED at 8192 - s256 discarded per spec (no measurement)"
  FAILED="$FAILED s256"
fi
s128_measure S128b || FAILED="$FAILED S128b"

# ================= PHASE F: LDS sharing =================
say "##### PHASE F: LDS K/V sharing across GQA waves (on U4, C=64) #####"
u4_measure U4c || { say "U4 control C FAILED - aborting"; exit 1; }
for V in LDS16 LDS4; do
  case $V in LDS16) PP=$P_LDS16;; LDS4) PP=$P_LDS4;; esac
  if run_p4 "${V}_oracle_8192" "$PP" 64 "$FIX64" "8192" '.*' 1 "${V}_oracle_8192_fullP3"; then
    run_p4 "$V" "$PP" 64 "$FIX64" "184000,196608" "$MEAS_FILTER" 5 "${V}_on_U4_C64" \
      || FAILED="$FAILED $V"
  else
    say "$V oracle FAILED at 8192 - $V discarded per spec (no measurement)"
    FAILED="$FAILED $V"
  fi
  case $V in LDS16) B=d;; LDS4) B=e;; esac
  u4_measure "U4$B" || FAILED="$FAILED U4$B"
done

if [ -n "$FAILED" ]; then
  say "phase4 done WITH FAILURES:$FAILED -> $OUTROOT"
  exit 2
fi
say "phase4 done: $OUTROOT"
