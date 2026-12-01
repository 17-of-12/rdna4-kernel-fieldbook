#!/usr/bin/env bash
# E1 dot4 perf window driver ([gpu-host], 2026-11-27).
#
# Protocol: kernel-autotune/E1-DOT4.md "What to time" + "Control" +
# pre-registered rule #2; task spec: 5 replays x 3 interleaved pairs,
# same-run base control, through the oracle-gated measure_span.py
# protocol (entry gates, 5 device replays, production drained and
# restored around each run by measure_span.py itself).
#
# Arms (both C=256 span kernel, %cS=256; base span_l1 text hash
# 526b4cade5cd == the U4_s256 campaign program cc5fabc150d7):
#   BASE = live deployed program 13762314b8c0 (progs/llm.comb_l1.loom)
#   VAR  = e1dot4 variant 2979095889d8 (progs/llm.e1dot4.loom)
#
# Fixtures: C=256 per-program subsets (fix256-base/fix256-var).
#   base arm  : raw-q reference, byte-verified here against the canonical
#               fixtures-p3-fp8-s256 directory (stream drift guard).
#   var arm   : same raw input files (the kernel's fptrunc quantizes q_in
#               on device) but e4m3(Q) expected partials (make_p3subsets
#               C25_Q8=1) - the variant's input semantics. The preflight
#               enforces input identity across arms and that the Q8 refs
#               actually differ.
# The first attempt's C=64 subsets are INVALID for these programs: the
# live kernel reads pm/pl/po with 256-wide rows, and the oracle correctly
# refused the dry run against them (fail-closed working as designed).
#
# Primary (decisive, pre-registered): g_ink_attn_split_span_l1,
#   4 spans x 1 token at depth 184,000 (positions 183,999 each):
#     p3_184000_s4deep_l1   (identity page map)
#     p3_184000_s4deepp_l1  (per-row random page map)
# Supporting (same run): s4deepd_l1, s4deepx_l1 (row isolation),
#   pos183999_l1 (single-span reference), s4deepx_swap_l1 (negative
#   control - the oracle MUST reject it on BOTH arms).
#
# Fail-closed: any failed measure_span invocation aborts the window
# (incomplete data vs the pre-registered design is not patched with
# partial pairs). measure_span.py restores production on all its own
# paths; the driver re-verifies after every run and never proceeds on
# an unhealthy production. Trap 29: every card-touching invocation is
# bounded with timeout.

set -Eeuo pipefail
ROOT=[user-home]/e1dot4-kl
C25=$ROOT/perf/c25
P=$ROOT/progs
BASE_PROG=$P/llm.comb_l1.loom
VAR_PROG=$P/llm.e1dot4.loom
BASE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
VAR_SHA=2979095889d8e4fe1ef68f18fc87516fe9539a30c59dfed7fa9aee395dd57ea0
FIX_BASE=$ROOT/perf/fix256-base
FIX_VAR=$ROOT/perf/fix256-var
CANON_S256=[user-home]/c2/fixtures-p3-fp8-s256
DRY_CASES="p3_8192_s4deep_l1,p3_8192_s4deepp_l1,p3_8192_s4deepx_swap_l1"
MAIN_CASES="p3_184000_s4deep_l1,p3_184000_s4deepp_l1,p3_184000_s4deepd_l1,p3_184000_s4deepx_l1,p3_184000_pos183999_l1,p3_184000_s4deepx_swap_l1"
UNIT=loom-serve-gfx12
PORT=8402
TS=$(date -u +%Y%m%dT%H%M%SZ)
STATE=$ROOT/perf/driver-state-$TS
mkdir -p "$STATE"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$STATE/driver.log"; }

# s4deepp reads the s4p paged arena at runtime; the subset generator omits
# it at deep depths (~1.5 GB at 184000 - "arenas/refs only at 8192").
# Materialize it deterministically (same side stream as the on-disk
# s4p_origins; the script cross-checks the permutations against the disk
# and fails closed on drift) and let the input-identity check below cover
# it across arms.
if [ ! -f "$FIX_BASE/p3_184000_s4p_arena.npy" ] || [ ! -f "$FIX_VAR/p3_184000_s4p_arena.npy" ]; then
  log "materializing p3_184000_s4p_arena (s4deepp runtime input) ..."
  for d in "$FIX_BASE" "$FIX_VAR"; do
    [ -f "$d/p3_184000_s4p_arena.npy" ] || /usr/bin/python3 "$C25/gen_s4p_arena.py" "$d" 184000
  done
fi

prod_healthy() {
  local sha
  timeout 30 sudo -n systemctl is-active "$UNIT" | grep -q '^active$' || return 1
  sha=$(sha256sum [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom | cut -d' ' -f1)
  [ "$sha" = "$BASE_SHA" ] || { log "program sha is $sha, expected $BASE_SHA"; return 1; }
  timeout 20 curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q . || return 1
  timeout 120 curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"inkling-fp8-4x192k","messages":[{"role":"user","content":"Reply with the single word: ok"}],"max_tokens":12,"temperature":1.0}' \
    | grep -q 'content' || return 1
  return 0
}

finish() {
  local rc=$?
  if [ "$rc" = 0 ]; then
    log "=== window complete rc=0; verifying production ==="
    if prod_healthy; then
      log "production healthy (program $BASE_SHA, models + completion ok)"
    else
      log "PRODUCTION NOT HEALTHY after a successful window - manual check required"
      rc=98
    fi
  else
    log "=== window ABORTED rc=$rc ==="
    if prod_healthy; then
      log "production healthy despite the abort"
    else
      log "PRODUCTION NOT HEALTHY after abort rc=$rc - measure_span restore failed; manual intervention required"
    fi
  fi
  echo "DRIVER rc=$rc" > "$STATE/DONE"
}
trap finish EXIT

log "=== E1 dot4 perf window $TS ==="

# ---- preflight (no card mutation) ------------------------------------------
[ "$(sha256sum "$BASE_PROG" | cut -d' ' -f1)" = "$BASE_SHA" ] || { log "FAIL: base program sha"; exit 1; }
[ "$(sha256sum "$VAR_PROG" | cut -d' ' -f1)" = "$VAR_SHA" ] || { log "FAIL: variant program sha"; exit 1; }
timeout 60 /usr/bin/python3 "$C25/fixture_program.py" --check "$FIX_BASE" --program "$BASE_PROG" >>"$STATE/driver.log" 2>&1 \
  || { log "FAIL: base fixture stamp"; exit 1; }
timeout 60 /usr/bin/python3 "$C25/fixture_program.py" --check "$FIX_VAR" --program "$VAR_PROG" >>"$STATE/driver.log" 2>&1 \
  || { log "FAIL: variant fixture stamp"; exit 1; }
# Q8 arm design: the variant kernels quantize q_in to e4m3 on device
# (fptrunc before the dot4f8), so the variant arm's EXPECTED partials are
# the e4m3(Q) reference (make_p3subsets C25_Q8=1) while the INPUT files
# (q/k/v buffers, meta, origins, arenas) must stay byte-identical across
# arms - the kernel does the quantization, not the fixture.
# base arm: every file must match the canonical C=256 P3 directory
# (full fixtures25.py run, raw-q reference) byte-for-byte.
CANON_OUT=$(cd /tmp && for f in $(cd "$FIX_BASE" && ls); do
  [ "$f" = "PROGRAM.sha256" ] && continue
  [ -f "$CANON_S256/$f" ] || continue
  cmp -s "$FIX_BASE/$f" "$CANON_S256/$f" || echo "MISMATCH: $f"
done | head -5)
[ -z "$CANON_OUT" ] || { log "FAIL: base fixtures differ from canonical s256: $CANON_OUT"; exit 1; }
# variant arm: input files byte-identical to the base arm (hence canonical)
VAR_INP=$(cd "$FIX_VAR" && ls | grep -vE '_(pm|pl|po)\.npy$' | while read -r f; do
  [ "$f" = "PROGRAM.sha256" ] && continue
  cmp -s "$f" "$FIX_BASE/$f" || echo "MISMATCH: $f"
done | head -5)
[ -z "$VAR_INP" ] || { log "FAIL: variant input fixtures differ from base: $VAR_INP"; exit 1; }
# sanity: the Q8 expected partials must actually differ from the raw-q ones
# (if the quantization were a no-op the variant would be re-measured
# against the base's own reference)
Q8SAME=""
for f in p3_8192_s4deep_po.npy p3_184000_s4deep_po.npy p3_184000_s4deepd_po.npy p3_184000_s4deepp_po.npy p3_184000_s4deepx_po.npy; do
  cmp -s "$FIX_VAR/$f" "$FIX_BASE/$f" && Q8SAME="$Q8SAME $f"
done
[ -z "$Q8SAME" ] || { log "FAIL: Q8 expected partials identical to raw-q: $Q8SAME (C25_Q8 not effective?)"; exit 1; }
log "preflight: programs + fixture stamps + base==canonical s256 + variant inputs==base + Q8 refs differ ok"
prod_healthy || { log "FAIL: production not healthy before start"; exit 1; }
log "preflight: production healthy"

# ---- one measure_span run, fail-closed --------------------------------------
ms_run() { # $1 label, $2 program, $3 fixtures, $4 out, $5 cases, $6 depths, $7 variant-tag
  local label=$1 prog=$2 fix=$3 out=$4 cases=$5 depths=$6 tag=$7
  log "=== $label start: depths=$depths replays=5 cases=$cases ==="
  # GATE 1a pin: the card runs pinned to max clocks (power_dpm_force_ 
  # performance_level=high); measure_span REFUSES a mismatch so a clock-state 
  # drift can never again invalidate the window (RESULTS 43, 2026-11-27).
  timeout 3600 env C25_SPLITS=256 /usr/bin/python3 "$C25/measure_span.py" \
    --program "$prog" --fixtures "$fix" --out "$ROOT/perf/$out" \
    --p3 --depths "$depths" --cases "$cases" --replays 5 \
    --expect-force-level high \
    --allow-context-eviction \
    --variant "$tag" > "$ROOT/perf/$out.driver.log" 2>&1
  local rc=$?
  if [ "$rc" != 0 ]; then
    log "FAIL: $label exit=$rc (see $ROOT/perf/$out.driver.log); tail:"
    tail -8 "$ROOT/perf/$out.driver.log" | tee -a "$STATE/driver.log"
    return "$rc"
  fi
  log "$label done; verifying production"
  prod_healthy || { log "FAIL: production unhealthy after $label"; return 97; }
  return 0
}

# ---- dry (8192): validate pipeline on both arms before 184k card time -------
ms_run "dry-base" "$BASE_PROG" "$FIX_BASE" "dry-base" "$DRY_CASES" 8192 "e1dot4-base-dry" || exit 1
ms_run "dry-var"  "$VAR_PROG"  "$FIX_VAR"  "dry-var"  "$DRY_CASES" 8192 "e1dot4-var-dry"  || exit 1
log "dry runs ok (oracle + entry gates + negative control validated on both arms)"

# ---- main: 3 interleaved (base, variant) pairs at 184000, 5 replays --------
for i in 1 2 3; do
  ms_run "base-p$i" "$BASE_PROG" "$FIX_BASE" "main-b$i" "$MAIN_CASES" 184000 "e1dot4-base-p$i" || exit 1
  ms_run "var-p$i"  "$VAR_PROG"  "$FIX_VAR"  "main-v$i" "$MAIN_CASES" 184000 "e1dot4-var-p$i"  || exit 1
  log "pair $i complete"
done

log "=== all 6 main runs complete ==="
exit 0
