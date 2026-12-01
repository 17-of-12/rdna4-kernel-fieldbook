#!/bin/bash
# spanfault_window.sh - bash-level window driver (AGENTS.md trap 29).
#
# The python core (run_spanfault.py) restores production in its finally
# and writes a RESTORED marker. This wrapper is the SECOND net: an
# EXIT/INT/TERM trap kills the whole core process group (setsid) and
# runs restore_fallback.py, which restores + verifies unless the marker
# says the core already did. The abort test (SPANFAULT_DRYRUN=1, killed
# mid-run) proves the trap path end to end.
#
# usage: spanfault_window.sh <outdir> <orig_module> <hv_module> <fr_module> [replays]
#        (all args forwarded to run_spanfault.py)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$(cd "$1" 2>/dev/null && pwd)" || { echo "BAD_OUTDIR: $1" >&2; exit 1; }
shift
mkdir -p "$OUT"

log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$OUT/window.log"; }

do_fallback() {
  local rc=${1:-$?}
  trap - EXIT INT TERM
  log "wrapper: core exit rc=$rc; killing core group + fallback restore"
  kill -TERM -- -"$CORE" 2>/dev/null
  wait "$CORE" 2>/dev/null
  ( cd "$HERE" && python3 restore_fallback.py "$OUT" ) >>"$OUT/window.log" 2>&1
  local frc=$?
  log "wrapper: fallback rc=$frc (details in $OUT/window.log + fallback-restore.log)"
  exit "$rc"
}
trap 'do_fallback 143' INT TERM
trap 'do_fallback' EXIT

log "wrapper: spanfault window starting (outdir=$OUT, args: $*)"
setsid python3 "$HERE/run_spanfault.py" "$OUT" "$@" >>"$OUT/window.log" 2>&1 &
CORE=$!
wait "$CORE"
RC=$?
log "wrapper: core rc=$RC"
exit "$RC"
