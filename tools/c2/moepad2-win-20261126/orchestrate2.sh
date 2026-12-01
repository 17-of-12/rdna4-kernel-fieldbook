#!/usr/bin/env bash
# orchestrate2.sh — moe_pad re-run card window (corrected control rule),
# on [gpu-host]. Sequence is pre-registered in README.md (frozen before the
# first run):
#
#   0 preflight: pinned shas, service active, drop-in's program == A
#   1 fresh backup of the production drop-in
#   2 deploy A (fresh restart under the production program)
#   3 A-to-A noise probe, FIRST THING before any A/B pair:
#        run A -> runs/AA1_t256 ; run A -> runs/AA2_t256
#   4 three interleaved A/B pairs at t=256: A B A B A B
#   5 restore production drop-in from the backup + independent verification
#
# Caps (pre-registered): stop at >= 75 min elapsed at a pair boundary
# (margin inside the 90-min task cap for restore + analysis); the analyzer
# flags the window UNDERPOWERED. On ANY failure after the backup exists,
# the ERR trap restores production FIRST, then halts: a measurement that
# does not restore the service is an outage.
set -Eeuo pipefail

WIN=[user-home]/c2/moepad2-win-20261126
SV=$WIN/serve-variant.sh
A_SHA=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
B_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
DRIVER_SHA=c926cdf893713b0a95f7d71c4459da728fb8114c17a42f0f09aacc368cc2c4e7
CHECKS_SHA=ea5b29f94c4bd55c519afbf6d799fd4d20963cb07e215ed12a536297547210d7
MODA_SHA=5321a562242e59f5c516900284b89503864822fd9842989d7dc981bf91f48708
MODB_SHA=77ade4129244932cc2d0b2c3e9219923465c8764c36b0ce2045f158ee9e3ac1e
PAIRS=3
CAP_S=4500   # 75 min at a pair boundary (task cap: 90 min total)
START=$(date +%s)
LOG=$WIN/orchestrate.log
mkdir -p "$WIN/runs"
RESTORED=0

log() { echo "[orchestrate2] $(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }
elapsed_s() { echo $(( $(date +%s) - START )); }

cap_check() { # returns 1 (stop) when the window must end
  if [ "$(elapsed_s)" -ge "$CAP_S" ]; then
    log "CAP: elapsed $(elapsed_min) min >= $((CAP_S / 60)) min — stopping (UNDERPOWERED)"
    return 1
  fi
  return 0
}

final_restore() {
  [ "$RESTORED" = 1 ] && return 0
  RESTORED=1
  [ -d "$WIN/backup" ] || { log "no backup dir — nothing to restore"; return 0; }
  log "RESTORE: production drop-in from $WIN/backup"
  if ! "$SV" restore --from "$WIN/backup/10-variant.conf" >>"$LOG" 2>&1; then
    log "CRITICAL: serve-variant restore FAILED — MANUAL INTERVENTION REQUIRED"
    return 1
  fi
  FINSHA=$(python3 - <<'EOF'
import json, os, re, hashlib
cands = ["/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf",
         "/etc/systemd/system/loom-serve-gfx12.d/10-variant.conf"]
txt = open([c for c in cands if os.path.exists(c)][0]).read()
doc = re.search(r"--model=(\S+)", txt).group(1)
mj = json.load(open(doc))["model"]["path"]
prog = mj.rsplit("/model.json", 1)[0] + "/program/llm.loom"
print(hashlib.sha256(open(prog, "rb").read()).hexdigest())
EOF
)
  [ "$FINSHA" = "$A_SHA" ] || { log "CRITICAL: post-restore program sha $FINSHA != $A_SHA"; return 1; }
  [ "$(systemctl is-active loom-serve-gfx12)" = "active" ] || { log "CRITICAL: service not active after restore"; return 1; }
  curl -sf -m 10 http://127.0.0.1:8402/v1/models >/dev/null || { log "CRITICAL: /v1/models failed after restore"; return 1; }
  log "RESTORE verified: program $FINSHA, service active, /v1/models ok"
}

trap 'rc=$?; if [ $rc -ne 0 ] && [ $RESTORED -ne 1 ]; then log "FATAL (rc=$rc) near line $LINENO — restoring production FIRST"; { final_restore || true; }; log "DRIVER HALTED (rc=$rc)"; fi; exit $rc' ERR

log "=== orchestrate2 start (pairs=$PAIRS, cap=$((CAP_S / 60)) min)"

# ---- 0. preflight: pinned files, production state -------------------------
[ "$(sha "$SV")" = "$SV_SHA" ] || die "serve-variant.sh sha mismatch"
[ "$(sha "$WIN/run_moepad2.py")" = "$DRIVER_SHA" ] || die "run_moepad2.py sha mismatch"
[ "$(sha "$WIN/moe_checks.loom")" = "$CHECKS_SHA" ] || die "moe_checks.loom sha mismatch"
[ "$(sha "$WIN/module_A.loom")" = "$MODA_SHA" ] || die "module_A sha mismatch"
[ "$(sha "$WIN/module_B.loom")" = "$MODB_SHA" ] || die "module_B sha mismatch"
[ "$(sha "$WIN/pkgs/A/program/llm.loom")" = "$A_SHA" ] || die "arm A program sha mismatch"
[ "$(sha "$WIN/pkgs/B/program/llm.loom")" = "$B_SHA" ] || die "arm B program sha mismatch"
[ -x "$SV" ] || chmod +x "$SV"
log "preflight: pinned files verified"

[ "$(systemctl is-active loom-serve-gfx12)" = "active" ] \
  || die "loom-serve-gfx12 not active at window start"
RUNSHA=$(python3 - <<'EOF'
import os, re, json, hashlib
cands = ["/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf",
         "/etc/systemd/system/loom-serve-gfx12.d/10-variant.conf"]
paths = [c for c in cands if os.path.exists(c)]
if len(paths) != 1:
    raise SystemExit(f"drop-in dir ambiguous or missing: {paths}")
txt = open(paths[0]).read()
doc = re.search(r"--model=(\S+)", txt).group(1)
mj = json.load(open(doc))["model"]["path"]
prog = mj.rsplit("/model.json", 1)[0] + "/program/llm.loom"
print(hashlib.sha256(open(prog, "rb").read()).hexdigest())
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

# ---- 2+3. deploy A, then the A-to-A noise probe (first thing) --------------
log "--- deploy A (fresh restart, $(elapsed_min) min elapsed)"
"$SV" deploy "$WIN/pkgs/A" --doc "$WIN/docs/A-deploy.json" >>"$LOG" 2>&1 \
  || die "arm A deploy (pre-probe) failed"
log "--- probe run 1 of 2: arm A, t=256 ($(elapsed_min) min elapsed)"
python3 "$WIN/run_moepad2.py" A 256 "$WIN/runs/AA1_t256" >>"$LOG" 2>&1 \
  || die "probe run AA1 failed"
log "--- probe run 2 of 2: arm A, t=256 ($(elapsed_min) min elapsed)"
python3 "$WIN/run_moepad2.py" A 256 "$WIN/runs/AA2_t256" >>"$LOG" 2>&1 \
  || die "probe run AA2 failed"
log "probe complete ($(elapsed_min) min elapsed)"

# ---- 4. interleaved A/B pairs at t=256 -------------------------------------
for p in $(seq 1 "$PAIRS"); do
  cap_check || { log "stopping before pair $p (cap); analyzer will flag UNDERPOWERED"; break; }
  log "--- pair $p: arm A (deploy, $(elapsed_min) min elapsed)"
  "$SV" deploy "$WIN/pkgs/A" --doc "$WIN/docs/A-deploy.json" >>"$LOG" 2>&1 \
    || die "arm A deploy (pair $p) failed"
  log "--- pair $p: arm A (measure t=256, $(elapsed_min) min elapsed)"
  python3 "$WIN/run_moepad2.py" A 256 "$WIN/runs/A${p}_t256" >>"$LOG" 2>&1 \
    || die "arm A measurement (pair $p) failed"
  log "--- pair $p: arm B (deploy, $(elapsed_min) min elapsed)"
  "$SV" deploy "$WIN/pkgs/B" --doc "$WIN/docs/B-deploy.json" >>"$LOG" 2>&1 \
    || die "arm B deploy (pair $p) failed"
  log "--- pair $p: arm B (measure t=256, $(elapsed_min) min elapsed)"
  python3 "$WIN/run_moepad2.py" B 256 "$WIN/runs/B${p}_t256" >>"$LOG" 2>&1 \
    || die "arm B measurement (pair $p) failed"
done

# ---- 5. final: restore production + verify ---------------------------------
log "--- final: restore production ($(elapsed_min) min elapsed)"
final_restore || die "production restore FAILED — manual intervention"
log "=== window complete: production restored, total $(elapsed_min) min"
