#!/usr/bin/env bash
# orchestrate.sh — the moe_pad A/B card window, on [gpu-host].
#
# Interleaved pairs (trap 13: ratios only within the same window; cross-session
# drift up to ~5%):  A B A B A B at t=256 (3 pairs, 5 replays per run per
# case), plus one A B pair at t=512 if elapsed < 65 min at the decision point
# (DO512=0 forces off, DO512=1 forces on).
#
# Arm switching goes through serve-variant.sh (deploy/restore), the sanctioned
# card tool: every deploy restarts the unit and verifies (program sha,
# readiness, a real completion). The measurement driver (run_moepad.py)
# stops the service itself for the benchmark (drain -> zero in-flight ->
# stop) and restores it on any failure; on success it leaves it stopped and
# the next deploy restarts it.
#
# Final step: serve-variant restore of the production drop-in from the
# window backup + independent verification. Production is never left on an
# arm.
set -Eeuo pipefail

WIN=[user-home]/c2/moepad-win-20261127
SV=$WIN/serve-variant.sh
A_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
B_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
CHECKS_SHA=ea5b29f94c4bd55c519afbf6d799fd4d20963cb07e215ed12a536297547210d7
MODA_SHA=5321a562242e59f5c516900284b89503864822fd9842989d7dc981bf91f48708
MODB_SHA=77ade4129244932cc2d0b2c3e9219923465c8764c36b0ce2045f158ee9e3ac1e
RUNSHA_DRIVER=47363e7e9069f4a2cd5c5ef473238bb2dd39e0a2d57afdcdb6653b4edc3e5222
PAIRS=${PAIRS:-3}
DO512=${DO512:-auto}
START=$(date +%s)
LOG=$WIN/orchestrate.log

log() { echo "[orchestrate] $(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }

log "=== orchestrate start (pairs=$PAIRS, do512=$DO512)"

# ---- 0. preflight: pinned files, production state -------------------------
[ "$(sha "$SV")" = "$SV_SHA" ] || die "serve-variant.sh sha mismatch"
[ "$(sha "$WIN/run_moepad.py")" = "$RUNSHA_DRIVER" ] || die "run_moepad.py sha mismatch"
[ "$(sha "$WIN/moe_checks.loom")" = "$CHECKS_SHA" ] || die "moe_checks.loom sha mismatch"
[ "$(sha "$WIN/module_A.loom")" = "$MODA_SHA" ] || die "module_A sha mismatch"
[ "$(sha "$WIN/module_B.loom")" = "$MODB_SHA" ] || die "module_B sha mismatch"
[ "$(sha "$WIN/pkgs/A/program/llm.loom")" = "$A_SHA" ] || die "arm A program sha mismatch"
[ "$(sha "$WIN/pkgs/B/program/llm.loom")" = "$B_SHA" ] || die "arm B program sha mismatch"
[ -x "$SV" ] || chmod +x "$SV"
log "preflight: pinned files verified"

[ "$(systemctl is-active loom-serve-gfx12)" = "active" ] \
  || die "loom-serve-gfx12 not active at window start"
RUNSHA=$(python3 - "$SV" <<'EOF'
import sys
sys.path.insert(0, "[user-home]/c2/scratch")
import measure_span as ms
# resolve the running drop-in's program sha the same way serve-variant does
import subprocess, re
unit = "loom-serve-gfx12"
for cand in (f"/etc/systemd/system/{unit}.service.d/10-variant.conf",
             f"/etc/systemd/system/{unit}.d/10-variant.conf"):
    try:
        txt = open(cand).read()
        break
    except FileNotFoundError:
        txt = None
if txt is None:
    raise SystemExit("NO_DROPIN")
m = re.search(r"--model=(\S+)", txt)
doc = m.group(1)
import json
mj = json.load(open(doc))["model"]["path"]
prog = mj.rsplit("/model.json", 1)[0] + "/program/llm.loom"
print(__import__("hashlib").sha256(open(prog, "rb").read()).hexdigest())
EOF
)
[ "$RUNSHA" = "$A_SHA" ] || die "deployed program is $RUNSHA, expected production $A_SHA"
curl -sf -m 10 http://127.0.0.1:8402/v1/models >/dev/null || die "/v1/models failed"
log "preflight: production active on $A_SHA"

# ---- 1. save the production drop-in (provenance; refuses if it exists) ----
if [ -d "$WIN/backup" ]; then
  log "backup dir already present (window rerun) — reusing"
else
  "$SV" backup "$WIN/backup" >>"$LOG" 2>&1 || die "serve-variant backup failed"
  log "production drop-in backed up to $WIN/backup"
fi

# ---- 2. interleaved pairs at t=256 ----------------------------------------
for p in $(seq 1 "$PAIRS"); do
  log "--- pair $p: arm A (deploy)"
  "$SV" deploy "$WIN/pkgs/A" --doc "$WIN/docs/A-deploy.json" >>"$LOG" 2>&1 \
    || die "arm A deploy (pair $p) failed"
  log "--- pair $p: arm A (measure t=256, $(elapsed_min) min elapsed)"
  python3 "$WIN/run_moepad.py" A 256 "$WIN/runs/A${p}_t256" >>"$LOG" 2>&1 \
    || die "arm A measurement (pair $p) failed"
  log "--- pair $p: arm B (deploy)"
  "$SV" deploy "$WIN/pkgs/B" --doc "$WIN/docs/B-deploy.json" >>"$LOG" 2>&1 \
    || die "arm B deploy (pair $p) failed"
  log "--- pair $p: arm B (measure t=256, $(elapsed_min) min elapsed)"
  python3 "$WIN/run_moepad.py" B 256 "$WIN/runs/B${p}_t256" >>"$LOG" 2>&1 \
    || die "arm B measurement (pair $p) failed"
done

# ---- 3. optional t=512 pair -----------------------------------------------
case "$DO512" in
  0) log "t=512 pair: disabled (DO512=0)" ;;
  1) DO512=1 ;;
  auto) if [ "$(elapsed_min)" -lt 65 ]; then DO512=1; else DO512=0; fi ;;
  *) die "bad DO512: $DO512" ;;
esac
if [ "$DO512" = "1" ]; then
  log "--- t=512 pair: arm A (deploy, $(elapsed_min) min elapsed)"
  "$SV" deploy "$WIN/pkgs/A" --doc "$WIN/docs/A-deploy.json" >>"$LOG" 2>&1 \
    || die "arm A deploy (t512) failed"
  python3 "$WIN/run_moepad.py" A 512 "$WIN/runs/A4_t512" >>"$LOG" 2>&1 \
    || die "arm A measurement (t512) failed"
  log "--- t=512 pair: arm B (deploy, $(elapsed_min) min elapsed)"
  "$SV" deploy "$WIN/pkgs/B" --doc "$WIN/docs/B-deploy.json" >>"$LOG" 2>&1 \
    || die "arm B deploy (t512) failed"
  python3 "$WIN/run_moepad.py" B 512 "$WIN/runs/B4_t512" >>"$LOG" 2>&1 \
    || die "arm B measurement (t512) failed"
else
  log "t=512 pair: skipped (elapsed $(elapsed_min) min >= 65 at decision, or forced off)"
fi

# ---- 4. final: restore production + verify ---------------------------------
log "--- final: restore production ($(elapsed_min) min elapsed)"
"$SV" restore --from "$WIN/backup/10-variant.conf" >>"$LOG" 2>&1 \
  || die "production restore FAILED — manual intervention"
FINSHA=$(python3 - <<'EOF'
import json, re, hashlib
txt = open("/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"
           if __import__("os").path.exists("/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf")
           else "/etc/systemd/system/loom-serve-gfx12.d/10-variant.conf").read()
doc = re.search(r"--model=(\S+)", txt).group(1)
mj = json.load(open(doc))["model"]["path"]
prog = mj.rsplit("/model.json", 1)[0] + "/program/llm.loom"
print(hashlib.sha256(open(prog, "rb").read()).hexdigest())
EOF
)
[ "$FINSHA" = "$A_SHA" ] || die "post-restore program sha $FINSHA != production $A_SHA"
[ "$(systemctl is-active loom-serve-gfx12)" = "active" ] || die "service not active after restore"
curl -sf -m 10 http://127.0.0.1:8402/v1/models >/dev/null || die "/v1/models failed after restore"
log "=== window complete: production restored ($FINSHA), total $(elapsed_min) min"
