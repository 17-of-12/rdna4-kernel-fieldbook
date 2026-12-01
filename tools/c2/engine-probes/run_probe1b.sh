#!/bin/bash
# run_probe1b.sh — bounded, trap-verified run of probe 1b against the LIVE
# service on [gpu-host]. The probe never stops or restarts the service; the EXIT
# trap re-verifies the service is still active and the deployed program sha
# is unchanged, and reports any deviation loudly. No restore is performed
# because nothing is ever stopped (trap-restore per trap 29 is a no-op here
# by construction; if the service is down on exit, that is reported, not
# papered over, and left for the operator — restarting production is not a
# probe action).
set -u
PREFIX=[user-home]/prefix
cd "$PREFIX" || { echo "ERR: no $PREFIX"; exit 1; }
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
sha() { sha256sum "$PROG" | cut -d' ' -f1; }
report_state() {
  local svc
  svc=$(systemctl is-active loom-serve-gfx12)
  echo "trap: service=$svc program_sha=$(sha)"
  if [ "$svc" != "active" ]; then
    echo "TRAP-ALERT: loom-serve-gfx12 is NOT active at probe end. The probe "
    "never stops it; this is an incident to report, not to auto-restart."
  fi
  if [ "$(sha)" != "113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224" ]; then
    echo "TRAP-ALERT: deployed program sha changed during the probe."
  fi
}
trap report_state EXIT
echo "pre: service=$(systemctl is-active loom-serve-gfx12) program_sha=$(sha)"
SALT=$1
timeout 1800 python3 probe_prefix_reuse_60k.py \
  --base http://127.0.0.1:8402 \
  --out "$PREFIX/probe1b-$SALT.json" \
  --salt "$SALT"
rc=$?
echo "wrapper rc=$rc"
exit $rc
