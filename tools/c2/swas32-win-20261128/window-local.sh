#!/usr/bin/env bash
# window-local.sh - swas32 card window orchestrator (runs on the REPO HOST).
#
#   1. repo pre-checks (variant + live base + rules + drivers, all pinned)
#   2. rsync the pinned staging to GPU_HOST [user-home]/swas32-win/
#   3. on GPU_HOST: window-GPU_HOST.sh [--dry-kill first, then the real window]
#   4. rsync the captures back, run the pre-registered gate (card_equiv_gate.py)
#      + verdict (analyze_timing.py) LOCALLY (emulator reference + numpy)
#   5. WIN  -> predeploy soak + deploy (authorized swap of program/llm.loom)
#      else  -> report, deploy nothing (production is already restored by the
#               card-side drivers / backstop)
#
# usage:  window-local.sh [--dry-kill]   (default: full window)
set -Eeuo pipefail

WIN=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$WIN/../../.." && pwd)
GPU_HOST=[user]@192.0.2.15
GPU_HOST_ROOT=[user-home]/swas32-win
RES=$WIN/results
LOG=$WIN/logs/orchestrator.log
mkdir -p "$WIN/logs" "$RES"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

LIVE_SHA=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
VARIANT_SHA=9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504
MSHA=6151725e5a161441639a2a10bb26da6d6248a006e207fb979fb936348b13e47e
FPPIN=5cab213c40492cd901689edbf87036d8c224ae253d44a8dd8eee130871744730

mark "=== window-local start ==="

# --- 1. repo pre-checks ---------------------------------------------------------
[ "$(sha "$REPO/tmp/reproduce/headp40v2/llm.headp40v2.loom")" = "$LIVE_SHA" ] \
  || { mark "ABORT: live base copy not $LIVE_SHA"; exit 2; }
[ "$(sha "$REPO/tmp/reproduce/swa_s32/llm.swas32.loom")" = "$VARIANT_SHA" ] \
  || { mark "ABORT: variant not $VARIANT_SHA"; exit 2; }
[ "$(sha "$REPO/tools/c2/measure_span.py")" = "$MSHA" ] \
  || { mark "ABORT: measure_span.py drifted from pin"; exit 2; }
[ "$(sha "$REPO/tools/c2/fixture_program.py")" = "$FPPIN" ] \
  || { mark "ABORT: fixture_program.py drifted from pin"; exit 2; }
[ -f "$WIN/staging-manifest.json" ] || { mark "ABORT: run build_staging.py first"; exit 2; }
mark "pre-checks ok (live base + variant + measure_span pinned)"

# --- 2. stage to GPU_HOST -----------------------------------------------------------
ssh -o BatchMode=yes "$GPU_HOST" "mkdir -p $GPU_HOST_ROOT/{tim/fixtures,results,logs,tools}"
# eq staging exactly as pinned in the manifest (modules + fixtures)
rsync -a "$WIN/staging/" "$GPU_HOST:$GPU_HOST_ROOT/staging/"
# timing staging: the two walk modules + pins (pinned by timing_pins.json on the card);
# the arena fixtures are the spanfault-repaired shared copies, taken on GPU_HOST
rsync -a [user-home]/swas32-win/module_base.loom [user-home]/swas32-win/module_cand.loom \
         [user-home]/swas32-win/timing_pins.json "$GPU_HOST:$GPU_HOST_ROOT/tim/"
ssh -o BatchMode=yes "$GPU_HOST" "rm -f $GPU_HOST_ROOT/tim/fixtures/fa_meta.npy $GPU_HOST_ROOT/tim/fixtures/fa_orig.npy; cp [user-home]/c2/fulladv/fixtures/fa_meta.npy [user-home]/c2/fulladv/fixtures/fa_orig.npy $GPU_HOST_ROOT/tim/fixtures/"
# drivers, rules, window script, shared tools, measure_span, manifest
rsync -a "$WIN/run_equiv.py" "$WIN/run_timing.py" "$WIN/card_equiv_gate.py" "$WIN/analyze_timing.py" \
         "$WIN/rules.json" "$WIN/window-GPU_HOST.sh" "$WIN/predeploy_swas32.sh" "$WIN/deploy_swas32.sh" \
         "$WIN/win-setup.sh" "$WIN/staging-manifest.json" \
         "$REPO/tools/c2/measure_span.py" "$REPO/tools/c2/fixture_program.py" \
         "$GPU_HOST:$GPU_HOST_ROOT/"
rsync -a "$REPO/tools/c2/c4_ladder.py" \
         "$REPO/tools/c2/deployfail-20261127/health_probe.py" \
         "$GPU_HOST:$GPU_HOST_ROOT/tools/"
mark "staged to GPU_HOST"

# --- 3. card phases ----------------------------------------------------------------
if [ "${1:-}" = "--dry-kill" ]; then
  mark "--- dry-kill (trap 29 proof) ---"
  timeout 5400 ssh -o BatchMode=yes "$GPU_HOST" "bash $GPU_HOST_ROOT/window-GPU_HOST.sh --dry-kill" 2>&1 | tee -a "$LOG" \
    || { mark "ABORT: dry-kill failed (backstop did not restore production)"; exit 3; }
  ssh -o BatchMode=yes "$GPU_HOST" "cat $GPU_HOST_ROOT/dry-kill-verdict.json" | tee "$RES/dry-kill-verdict.json"
  mark "=== dry-kill complete: backstop proven ==="
  exit 0
fi

mark "--- real window (eq + timing) ---"
timeout 10800 ssh -o BatchMode=yes "$GPU_HOST" "bash $GPU_HOST_ROOT/window-GPU_HOST.sh" 2>&1 | tee -a "$LOG" \
  || { mark "ABORT: card window failed"; exit 3; }

# --- 4. gate + verdict (local) --------------------------------------------------------
rsync -a "$GPU_HOST:$GPU_HOST_ROOT/eq-results/" "$RES/equiv/"
rsync -a "$GPU_HOST:$GPU_HOST_ROOT/timing-results/" "$RES/timing/"
mark "captures back: $(du -sh "$RES/equiv" "$RES/timing" | cut -f1 | tr '\n' ' ')"

mark "--- equivalence gate (pre-registered rules) ---"
python3 "$WIN/card_equiv_gate.py" "$RES/equiv/cap" [user-home]/swa/runs \
  "$WIN/rules.json" "$RES/gate.json" | tee -a "$LOG"
GATE_OK=$(python3 -c "import json,sys; print(1 if json.load(open('$RES/gate.json')).get('pass') else 0)")

mark "--- timing verdict (pre-registered rules) ---"
python3 "$WIN/analyze_timing.py" "$RES/timing/results.json" "$RES/gate.json" \
  "$WIN/rules.json" "$RES/verdict.json" | tee -a "$LOG"
VERDICT=$(python3 -c "import json; print(json.load(open('$RES/verdict.json'))['verdict'])")
mark "verdict: $VERDICT (equivalence gate: $GATE_OK)"

# --- 5. deploy iff WIN ------------------------------------------------------------------
if [ "$VERDICT" = "WIN" ]; then
  mark "WIN: staging the WIN path (variant program + verdict + scratch package + deploy doc)"
  ssh -o BatchMode=yes "$GPU_HOST" "mkdir -p $GPU_HOST_ROOT/{progs,pkgs,docs}"
  rsync -a "$REPO/tmp/reproduce/swa_s32/llm.swas32.loom" "$GPU_HOST:$GPU_HOST_ROOT/progs/"
  rsync -a "$RES/verdict.json" "$RES/gate.json" "$GPU_HOST:$GPU_HOST_ROOT/results/"
  rsync -a "$WIN/win-setup.sh" "$GPU_HOST:$GPU_HOST_ROOT/"
  timeout 900 ssh -o BatchMode=yes "$GPU_HOST" "bash $GPU_HOST_ROOT/win-setup.sh" 2>&1 | tee -a "$LOG" \
    || { mark "ABORT: WIN-path staging failed - NO DEPLOY"; exit 3; }
  mark "--- predeploy soak (same-session live floor) ---"
  timeout 10800 ssh -o BatchMode=yes "$GPU_HOST" "bash $GPU_HOST_ROOT/predeploy_swas32.sh" 2>&1 | tee -a "$LOG" \
    || { mark "ABORT: predeploy soak failed - NO DEPLOY"; exit 3; }
  timeout 10800 ssh -o BatchMode=yes "$GPU_HOST" "bash $GPU_HOST_ROOT/deploy_swas32.sh" 2>&1 | tee -a "$LOG" \
    || { mark "ABORT: deploy failed (rollback ran per deploy script)"; exit 3; }
  mark "=== window-local complete: WIN, deployed ==="
else
  mark "verdict $VERDICT: NO DEPLOY (production was restored by the card-side drivers; nothing changed under [deploy-root])"
  mark "=== window-local complete: $VERDICT, nothing deployed ==="
fi
