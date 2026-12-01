#!/usr/bin/env bash
# Prefill-capacity sweep (engine lane), pre-registered before the first run.
#
# Question: does lowering `definition.prefill_capacity` (the packed epoch's
# token budget) trade a little prefill wall time for a large improvement in
# decode fairness while a long prefill runs?
#
# Rule (computed by analyze_sweep.py; thresholds fixed before the run):
#   baseline = probe2-run2.json (prefill_capacity 4096, 48.253 s wall,
#              T = 34/33/34 decode tokens per stream during the window)
#   For each arm (2048 then 1024):
#     FAIRER         every stream delivers >= 2 * baseline T
#     NOT_FAIRER     otherwise
#     PREFILL_SLOWER arm wall > 1.20 * baseline wall
#     PREFILL_OK     otherwise
#   Recommendation: the smallest capacity that is FAIRER and PREFILL_OK.
#   VOID if any arm failed, a program sha changed, or restore did not verify.
#
# Both arms are *registrations*: prefill_capacity is a model-document field,
# not a process flag (docs/src/serving/model-documents.md). The deploy doc
# reuses [deploy-root]/Inkling-2-Mini-fp8kv/model.json unchanged, so the program is
# the deployed 472c4e01 and no kernel is altered; only the epoch budget changes.
# Expect a fresh compile (~6.5 min from /v1/status) per arm.
#
# Usage (on [gpu-host], from [user-home]/c2/engine-probes/sweep):
#   ./run_sweep.sh preflight
#   ./run_sweep.sh 2048
#   ./run_sweep.sh 1024
#   ./run_sweep.sh restore
#   ./run_sweep.sh analyze
# Each deploy is followed by a probe run and a verified restore; the next arm
# starts only after restore reports OK.

set -Eeuo pipefail

SV=[user-home]/c2/engine-probes/serve-variant.sh
SVDIR=[user-home]/c2/engine-probes/serve-variant-backup
SERVE=loom-serve-gfx12
PORT=8402
BASE=http://127.0.0.1:${PORT}
HERE=[user-home]/c2/engine-probes/sweep
PROBE=[user-home]/c2/engine-probes/probe_prefill_fairness.py
DEPLOYED=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
PROGRAM=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom

say() { echo "[sweep] $*"; }
die() { echo "[sweep] REFUSING: $*" >&2; exit 1; }

live_sha() { sha256sum "$PROGRAM" | cut -d' ' -f1; }

preflight() {
  [ -x "$SV" ] || die "serve-variant.sh missing at $SV"
  [ -f "$HERE/arm-2048.json" ] && [ -f "$HERE/arm-1024.json" ] || die "arm docs missing"
  [ "$(live_sha)" = "$DEPLOYED" ] || die "live program is not $DEPLOYED"
  systemctl is-active --quiet "$SERVE" || die "service not active"
  if fuser /var/lock/loom-bench.lock >/dev/null 2>&1; then
    die "GPU lock held: a kernel-lane window is running"
  fi
  [ -e "$SVDIR/10-variant.conf" ] && die "backup already exists at $SVDIR (provenance; do not overwrite)"
  say "preflight ok: live sha $DEPLOYED, service active, lock free, no backup"
}

do_backup() {
  "$SV" backup "$SVDIR"
  [ -f "$SVDIR/10-variant.conf" ] || die "backup did not produce a drop-in"
  say "backup: $SVDIR/10-variant.conf sha $(sha256sum "$SVDIR/10-variant.conf" | cut -d' ' -f1)"
}

deploy_arm() {
  local arm=$1 doc="$HERE/arm-$1.json" out="$HERE/probe-$1.json"
  python3 - "$doc" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
cap = d["definition"]["prefill_capacity"]
assert cap in (2048, 1024), cap
assert d["model"]["path"] == "[deploy-root]/Inkling-2-Mini-fp8kv/model.json"
print("[sweep] arm doc ok: prefill_capacity=%d" % cap)
PY
  "$SV" deploy [deploy-root]/Inkling-2-Mini-fp8kv --doc "$doc"
  say "deployed arm $arm; probing"
  python3 "$PROBE" --base "$BASE" --out "$out"
  say "probe done: $out"
  "$SV" restore --from "$SVDIR/10-variant.conf"
  [ "$(live_sha)" = "$DEPLOYED" ] || die "post-restore program sha is $(live_sha), expected $DEPLOYED"
  say "restore verified: $DEPLOYED"
}

analyze() {
  local base="$HERE/../probe2-run2.json"
  python3 "$HERE/analyze_sweep.py" "$base" "$HERE/probe-2048.json" "$HERE/probe-1024.json"
}

case "${1:-}" in
  preflight) preflight ;;
  2048|1024)
    preflight
    [ -f "$SVDIR/10-variant.conf" ] || do_backup
    deploy_arm "$1"
    ;;
  restore) "$SV" restore --from "$SVDIR/10-variant.conf"; live_sha ;;
  analyze) analyze ;;
  *) echo "usage: $0 {preflight|2048|1024|restore|analyze}" >&2; exit 2 ;;
esac
