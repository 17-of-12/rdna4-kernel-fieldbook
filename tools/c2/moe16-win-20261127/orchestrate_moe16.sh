#!/usr/bin/env bash
# orchestrate_moe16.sh — the MoE M=16 row-tile A/B card window, on [gpu-host].
#
# Interleaved pairs (trap 13: ratios only within the same window):
#   pairs 1-3  t=64   (live 4/expert)   GATE
#   pairs 4-6  t=256  (live 16/expert)  GATE
#   pair 7     t=512  (live 32/expert)  DIAGNOSTIC ONLY (out of the frozen
#               gate; the emulator census pre-registered a regression
#               there, chain x1.33)
# 5 replays per case per run; 5 single-launch cases per run; the frozen
# analyzer (analyze_moe16.py, sha-pinned below) computes the verdict.
#
# Gate order (pre-registered, window README):
#   0. preflight: pinned files, production active on arm A's program
#      (which IS production), clock state recorded (clock/pre.json)
#   1. entry/compile/profile: DRY=1 mode deploys both arms and dry-
#      measures 1 replay of moe64_gu + moe64_cmb each (the M16 twins'
#      first card compile is arm B's), then HOLDS for the operator to
#      KILL the process — proving the trap-29 abort/restore path before
#      any real measurement exists (DRY_HOLD seconds)
#   2. per-slot A-vs-B dump agreement + A-arm y_final vs [ci-host] reference
#      (compare_moe16_dumps.py, per pair, gate)
#   3. perf: the frozen analyzer's verdict
#   4. soak ONLY if WIN: the winning arm serves real completions for
#      SOAK_MIN minutes on the card (production is restored after)
#
# Trap 29 (timeout and restore) — every card invocation bounded,
# production restored and verified on EVERY exit path including abort:
#   - every deploy/measure/dry invocation runs under `timeout` (with
#     -k backstop); the measurement harness itself bounds every single
#     loom-benchmark invocation (C25_CASE_TIMEOUT, patched measure_span,
#     sha-pinned below)
#   - SIGTERM/SIGINT to this script kills the in-flight child tree and
#     enters the EXIT trap (children run via `& wait` so bash does not
#     defer the trap until a long child finishes)
#   - the EXIT trap: kill any card process by name -> wait for the
#     exclusive benchmark lock (bounded) -> restore the production
#     drop-in via serve-variant (or verify-only if already production)
#     -> independent verification (drop-in doc, program sha, unit active,
#     /v1/models) -> record clock state
#   - the DRY run proves the trap by being killed during the hold
#
# Arm switching goes through serve-variant.sh (deploy/restore), the
# sanctioned card tool: every deploy restarts the unit and verifies
# (program sha, readiness, a real completion). The measurement driver
# stops the service itself (drain -> zero in-flight -> stop) and
# restores it on any failure; on success it leaves it stopped.
set -Eeuo pipefail

WIN=[user-home]/c2/moe16-win-20261127
SV=$WIN/serve-variant.sh
A_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
B_SHA=cf58e1a1093d69a05416e1755785d80119f39bcd2cc8da683d7ca9c0c6096f2a

# ---- pinned window files (frozen before the first measurement run) ----
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
MSHA_MEAS=9bb8e0bffbed6f593b15ef9188ad1e01bcc2dbe170fe1a744f2b6dfde9c9310d
MSHA_RUNDRIVER=b35b674b224b24d81393038110e967de0d044b66aa512691e81397adb43dca06
MSHA_DRY=32f167e3dcbf78a7876fac7dad5e247f4eafb6b7faa5910bb6b73c5175b8d482
MSHA_ANALYZE=81fe4eee61ea87931098b91a2cc5d2234c1e6f249f63adbc424c20a1e15a2888
MSHA_CMP=927263ab0eca113abbcd41877356897fd6ff55a3d52a5f4e579175b5002071f3
MSHA_CLOCK=9b287e7118b64c0f51df26f1d79f8665b87ab89c59cd3682e09c5a89817d76d5
MSHA_MODA=9cb1b92b2f400f1ca9a20a9bd7e77052f977be654f735b8b65cb07aa5861e6bf
MSHA_MODB=42eb4b16e08ae645c531312cea315e8cbb95601984fb9b1fa26e230aa0846e14
MSHA_CHECKSA=257619bf674136a8cd9f9478ef8dbf5d9e25fd8844106a25aaffdff190791e5c
MSHA_CHECKSB=4ebde6da76a1a89746c7baf444d6cf35ce724f056124b9322909515db2890344
MSHA_SETUP=6c1ff00947f0895416d0100f844211bb8683f25fbf78c367f2e11d72906342cd
MSHA_MANIFEST=da9e3f84ca0744128189ca17e98d965bae998e9fed828f242af0bb77dc70af39

DRY=${DRY:-0}            # 1 = trap-29 proof run (kill during DRY_HOLD)
DRY_HOLD=${DRY_HOLD:-1800}
DO512=${DO512:-1}        # diagnostic t=512 pair (default on)
SOAK_MIN=${SOAK_MIN:-15} # WIN-only serving soak duration
TO_DEPLOY=1200           # per deploy (restart + ready + completion)
TO_RUN=2400              # per measurement run (25 launches)
TO_DRY=1500              # per dry measurement (2 launches)
START=$(date +%s)
LOG=$WIN/orchestrate.log
WINDOW_DONE=0
PRODUCTION_DOC=""
PHASE=preflight

log() { echo "[orchestrate] $(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
elapsed_min() { echo $(( ($(date +%s) - START) / 60 )); }

current_doc() {
  python3 - <<'EOF'
import re, os
for cand in ("/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf",
             "/etc/systemd/system/loom-serve-gfx12.d/10-variant.conf"):
    if os.path.exists(cand):
        m = re.search(r"--model=(\S+)", open(cand).read())
        print(m.group(1) if m else "NO_MODEL_ARG")
        break
else:
    print("NO_DROPIN")
EOF
}

doc_prog_sha() {  # $1 = deploy doc -> sha of its program/llm.loom
  python3 - "$1" <<'EOF'
import json, sys, hashlib
mj = json.load(open(sys.argv[1]))["model"]["path"]
prog = mj.rsplit("/model.json", 1)[0] + "/program/llm.loom"
print(hashlib.sha256(open(prog, "rb").read()).hexdigest())
EOF
}

verify_production() {
  local curdoc cursha active
  curdoc=$(current_doc)
  [ "$curdoc" = "$PRODUCTION_DOC" ] || { log "verify: drop-in doc $curdoc != production $PRODUCTION_DOC"; return 1; }
  cursha=$(doc_prog_sha "$PRODUCTION_DOC")
  [ "$cursha" = "$A_SHA" ] || { log "verify: program sha $cursha != production $A_SHA"; return 1; }
  active=$(systemctl is-active loom-serve-gfx12)
  [ "$active" = "active" ] || { log "verify: service $active after restore"; return 1; }
  curl -sf -m 10 http://127.0.0.1:8402/v1/models >/dev/null \
    || { log "verify: /v1/models failed"; return 1; }
  log "verify: production OK (doc, program $cursha, active, /v1/models)"
  return 0
}

wait_card_free() {  # $1 = deadline seconds; 0 = lock acquired (card free)
  python3 - "$1" <<'EOF'
import fcntl, sys, time
fh = open("/var/lock/loom-bench.lock", "w")
deadline = time.time() + int(sys.argv[1])
while True:
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(0)
    except BlockingIOError:
        if time.time() > deadline:
            sys.exit(1)
        time.sleep(5)
EOF
}

# ---- trap 29: production restore + verify on EVERY exit path ----------
on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "$WINDOW_DONE" = "1" ]; then
    log "trap: clean completion (rc=$rc) — final verification for the record"
    verify_production || log "trap: post-window verification FAILED — MANUAL INTERVENTION REQUIRED"
    exit $rc
  fi
  log "trap: EXIT rc=$rc in phase=$PHASE before completion — restore path (trap 29)"
  # 1. nothing may hold the card: kill the driver/dry processes by name
  #    (their SIGTERM handler does the in-process restore first)
  pkill -TERM -f "c2/moe16-win-20261127/(run_moe16|dry_measure)\.py" 2>/dev/null || true
  # 2. wait (bounded) for the exclusive benchmark lock to be free
  if wait_card_free 3600; then
    log "trap: card free"
  else
    log "trap: CARD NOT FREE within 3600s — MANUAL INTERVENTION REQUIRED"
  fi
  # 3. restore production (or verify-only if the drop-in already is it)
  if [ -n "$PRODUCTION_DOC" ] && [ "$(current_doc)" = "$PRODUCTION_DOC" ]; then
    log "trap: drop-in already at production doc — verifying only"
  elif [ -f "$WIN/backup/10-variant.conf" ]; then
    PHASE=trap-restore
    timeout -k 120 1200 "$SV" restore --from "$WIN/backup/10-variant.conf" \
      >>"$LOG" 2>&1 \
      || log "trap: serve-variant restore FAILED — MANUAL INTERVENTION REQUIRED"
  else
    log "trap: NO BACKUP EXISTS — cannot restore — MANUAL INTERVENTION REQUIRED"
  fi
  verify_production \
    || log "trap: post-restore verification FAILED — MANUAL INTERVENTION REQUIRED"
  python3 "$WIN/clock_state.py" "$WIN/clock/trap.json" >>"$LOG" 2>&1 || true
  log "trap: done (rc=$rc)"
  exit $rc
}

on_sig() {
  log "signal received (phase=$PHASE) — killing in-flight children, entering the restore trap"
  pkill -TERM -P $$ 2>/dev/null || true
  sleep 3
  pkill -KILL -P $$ 2>/dev/null || true
  exit 143
}
trap on_exit EXIT
trap on_sig INT TERM

# long-running child: `timeout` bound + `& wait` so a trapped signal is not
# deferred until the child finishes (bash waits for foreground commands)
run_bounded() {  # $1 = seconds, $2 = label, $3... = command
  local secs=$1 label=$2; shift 2
  timeout -k 900 "$secs" "$@" &
  local cpid=$!
  local rc=0
  wait "$cpid" || rc=$?
  [ "$rc" -eq 0 ] && return 0
  die "$label failed (rc=$rc; 124=timed out, 137=SIGKILL after -k)"
}

log "=== orchestrate_moe16 start (dry=$DRY, do512=$DO512, soak_min=$SOAK_MIN)"

# ---- 0. preflight -------------------------------------------------------
# 0a. production state (read-only; first, so the trap always knows the
#     production doc even if a later preflight step fails)
PHASE=preflight-production
[ "$(systemctl is-active loom-serve-gfx12)" = "active" ] \
  || die "loom-serve-gfx12 not active at window start"
PRODUCTION_DOC=$(current_doc)
[ "$PRODUCTION_DOC" != "NO_DROPIN" ] && [ "$PRODUCTION_DOC" != "NO_MODEL_ARG" ] \
  || die "cannot resolve the production drop-in doc"
[ "$(doc_prog_sha "$PRODUCTION_DOC")" = "$A_SHA" ] \
  || die "deployed program is not production $A_SHA"
curl -sf -m 10 http://127.0.0.1:8402/v1/models >/dev/null || die "/v1/models failed"
log "preflight: production active (doc $PRODUCTION_DOC, program $A_SHA)"

# 0b. pinned window files
PHASE=preflight-files
[ "$(sha "$SV")" = "$SV_SHA" ] || die "serve-variant.sh sha mismatch"
[ "$(sha "$WIN/run_moe16.py")" = "$MSHA_RUNDRIVER" ] || die "run_moe16.py sha mismatch"
[ "$(sha "$WIN/dry_measure.py")" = "$MSHA_DRY" ] || die "dry_measure.py sha mismatch"
[ "$(sha "$WIN/analyze_moe16.py")" = "$MSHA_ANALYZE" ] || die "analyze_moe16.py sha mismatch (frozen analyzer modified!)"
[ "$(sha "$WIN/compare_moe16_dumps.py")" = "$MSHA_CMP" ] || die "compare_moe16_dumps.py sha mismatch"
[ "$(sha "$WIN/clock_state.py")" = "$MSHA_CLOCK" ] || die "clock_state.py sha mismatch"
[ "$(sha "$WIN/module_A.loom")" = "$MSHA_MODA" ] || die "module_A sha mismatch"
[ "$(sha "$WIN/module_B.loom")" = "$MSHA_MODB" ] || die "module_B sha mismatch"
[ "$(sha "$WIN/checks_A.loom")" = "$MSHA_CHECKSA" ] || die "checks_A sha mismatch"
[ "$(sha "$WIN/checks_B.loom")" = "$MSHA_CHECKSB" ] || die "checks_B sha mismatch"
[ "$(sha "$WIN/setup_window.sh")" = "$MSHA_SETUP" ] || die "setup_window.sh sha mismatch"
[ "$(sha "$WIN/pkgs/A/program/llm.loom")" = "$A_SHA" ] || die "arm A program sha mismatch"
[ "$(sha "$WIN/pkgs/B/program/llm.loom")" = "$B_SHA" ] || die "arm B program sha mismatch"
MSHA_NOW=$(sha [user-home]/c2/scratch/measure_span.py)
[ "$MSHA_NOW" = "$MSHA_MEAS" ] || die "measure_span.py sha mismatch (patched harness drifted)"
[ "$(sha "$WIN/fixtures/MANIFEST.json")" = "$MSHA_MANIFEST" ] || die "fixtures/MANIFEST.json sha mismatch"
# fixtures are the equivalence gate's ground truth (1.3 GB transferred):
# every file must match the [ci-host]-side MANIFEST.json byte-for-byte
# (manifest keys are relative to the window dir: fixtures/<f>, refs/<f>)
python3 - "$WIN" <<'EOF' || die "fixture/refs manifest mismatch (corrupt transfer)"
import hashlib, json, os, sys
win = sys.argv[1]
man = json.load(open(f"{win}/fixtures/MANIFEST.json"))
bad = []
for rel, e in sorted(man.items()):
    p = f"{win}/{rel}"
    if not os.path.exists(p):
        bad.append((rel, "missing"))
        continue
    if hashlib.sha256(open(p, "rb").read()).hexdigest() != e["sha256"]:
        bad.append((rel, "sha mismatch"))
if bad:
    print(f"manifest mismatch: {bad[:5]}", file=sys.stderr)
    raise SystemExit(1)
print(f"preflight: {len(man)} fixture/ref files match MANIFEST.json "
      f"({sum(e['bytes'] for e in man.values()):,} B)")
EOF
[ -x "$SV" ] || chmod +x "$SV"
log "preflight: pinned files verified (measure_span $MSHA_NOW)"

python3 "$WIN/clock_state.py" "$WIN/clock/pre.json" >>"$LOG" 2>&1 \
  || die "clock state preflight failed"
log "preflight: clock state recorded (clock/pre.json)"

# 0c. /tmp headroom: the iree benchmark's module cache lives in
#     /tmp/iree-loom-benchmark on the tmpfs; pair 6A died once to ENOSPC
#     there (2026-11-27: "Disk quota exceeded" while writing a raw log).
PHASE=preflight-tmp
TMP_MB=$(df -m /tmp | awk 'NR==2 {print $4}')
[ "$TMP_MB" -ge 10240 ] \
  || die "/tmp has only ${TMP_MB} MB free; need >= 10G for the iree module cache (clean /tmp scratch)"
log "preflight: /tmp headroom ${TMP_MB} MB ok"

# ---- 1. save the production drop-in (provenance; refuses if it exists) --
PHASE=backup
if [ -d "$WIN/backup" ]; then
  log "backup dir already present (window rerun) — reusing"
else
  run_bounded 600 "serve-variant backup" "$SV" backup "$WIN/backup"
  log "production drop-in backed up to $WIN/backup"
fi

# ---- 2. DRY run: entry/compile/profile gate for BOTH arms + trap proof --
if [ "$DRY" = "1" ]; then
  PHASE=dry-A
  run_bounded "$TO_DEPLOY" "arm A deploy (dry)" \
    "$SV" deploy "$WIN/pkgs/A" --doc "$WIN/docs/A-deploy.json"
  run_bounded "$TO_DRY" "arm A dry measurement" \
    python3 "$WIN/dry_measure.py" A "$WIN/dry/A"
  PHASE=dry-B
  run_bounded "$TO_DEPLOY" "arm B deploy (dry)" \
    "$SV" deploy "$WIN/pkgs/B" --doc "$WIN/docs/B-deploy.json"
  run_bounded "$TO_DRY" "arm B dry measurement" \
    python3 "$WIN/dry_measure.py" B "$WIN/dry/B"
  PHASE=dry-hold
  log "DRY: entry/compile/profile OK for both arms. HOLDING ${DRY_HOLD}s — KILL this process (pid $$) now to prove the trap-29 restore path. A clean hold exit ABORTS the window."
  sleep "$DRY_HOLD" &
  SPID=$!
  if wait "$SPID"; then
    die "DRY hold completed WITHOUT a kill — trap not proven; aborting (production will be restored)"
  fi
fi

# ---- 3. gate pairs: 1-3 t=64, 4-6 t=256 ------------------------------
pair_run() {  # $1 = pair, $2 = t
  local p=$1 t=$2 arm
  for arm in A B; do
    PHASE="deploy-${p}${arm}"
    run_bounded "$TO_DEPLOY" "arm $arm deploy (pair $p, t=$t)" \
      "$SV" deploy "$WIN/pkgs/$arm" --doc "$WIN/docs/$arm-deploy.json"
    PHASE="measure-${p}${arm}"
    log "--- pair $p: arm $arm measure t=$t ($(elapsed_min) min elapsed)"
    run_bounded "$TO_RUN" "arm $arm measurement (pair $p, t=$t)" \
      python3 "$WIN/run_moe16.py" "$arm" "$t" "$WIN/runs/${arm}${p}_t${t}"
  done
  PHASE="compare-$p"
  log "--- pair $p: A-vs-B dump agreement + y_final gates (t=$t)"
  python3 "$WIN/compare_moe16_dumps.py" "$WIN" "$t" "$p" \
    "$WIN/runs/A${p}_t${t}" "$WIN/runs/B${p}_t${t}" >>"$LOG" 2>&1 \
    || die "pair $p (t=$t) dump comparison FAILED — gate 2 not passed"
  log "--- pair $p: dump agreement PASS"
}

for p in 1 2 3; do pair_run "$p" 64; done
for p in 4 5 6; do pair_run "$p" 256; done

# ---- 4. diagnostic t=512 pair (out of gate) ---------------------------
if [ "$DO512" = "1" ]; then
  PHASE=diagnostic-512
  log "--- t=512 diagnostic pair (out of gate, $(elapsed_min) min elapsed)"
  for arm in A B; do
    run_bounded "$TO_DEPLOY" "arm $arm deploy (t512)" \
      "$SV" deploy "$WIN/pkgs/$arm" --doc "$WIN/docs/$arm-deploy.json"
    run_bounded "$TO_RUN" "arm $arm measurement (t512)" \
      python3 "$WIN/run_moe16.py" "$arm" "512" "$WIN/runs/${arm}7_t512"
  done
  if python3 "$WIN/compare_moe16_dumps.py" "$WIN" 512 7 \
      "$WIN/runs/A7_t512" "$WIN/runs/B7_t512" >>"$LOG" 2>&1; then
    log "t=512 diagnostic: dump agreement PASS"
  else
    log "t=512 diagnostic: dump agreement FAILED — recorded; OUT OF GATE (pre-registered); perf still reported"
  fi
else
  log "t=512 diagnostic pair: disabled (DO512=0)"
fi

# ---- 5. frozen analyzer (gate 3: perf) --------------------------------
PHASE=analyze
python3 "$WIN/analyze_moe16.py" "$WIN" >>"$LOG" 2>&1 \
  || die "analyzer failed (results not computable)"
VERDICT=$(python3 -c 'import json; print(json.load(open("'"$WIN"'/results.json"))["verdict"])')
log "=== perf gate verdict: $VERDICT ($(elapsed_min) min elapsed)"

# ---- 6. soak ONLY if WIN (the winning arm serves real traffic) --------
if [[ "$VERDICT" == WIN* ]]; then
  PHASE=soak
  log "--- soak: arm B (the WIN variant) serves for ${SOAK_MIN} min"
  run_bounded "$TO_DEPLOY" "soak deploy arm B" \
    "$SV" deploy "$WIN/pkgs/B" --doc "$WIN/docs/B-deploy.json"
  SOAK_OK=1
  END=$(( $(date +%s) + SOAK_MIN * 60 ))
  while [ "$(date +%s)" -lt "$END" ]; do
    if ! curl -sf -m 60 http://127.0.0.1:8402/v1/completions \
        -H "Content-Type: application/json" \
        -H "X-Loom-Model: inkling-fp8-4x192k" \
        -d '{"prompt":"Reply with OK.","max_tokens":16,"temperature":0,"seed":7}' \
        | grep -q '"text"'; then
      SOAK_OK=0
      log "soak: a completion failed"
      break
    fi
    sleep 60
  done
  [ "$(systemctl is-active loom-serve-gfx12)" = "active" ] && [ "$SOAK_OK" = "1" ] \
    || { SOAK_OK=0; log "soak: service not healthy at soak end"; }
  log "--- soak: $([ "$SOAK_OK" = 1 ] && echo PASS || echo FAIL) (${SOAK_MIN} min under arm B)"
  echo "{\"soak\": $( [ "$SOAK_OK" = 1 ] && echo true || echo false ), \"minutes\": $SOAK_MIN, \"arm\": \"B\"}" \
    > "$WIN/soak.json"
else
  log "soak: SKIPPED (verdict $VERDICT != WIN)"
fi

# ---- 7. final: restore production + verify + clock state post ---------
PHASE=final-restore
log "--- final: restore production ($(elapsed_min) min elapsed)"
run_bounded "$TO_DEPLOY" "production restore" \
  "$SV" restore --from "$WIN/backup/10-variant.conf"
verify_production || die "post-restore verification FAILED"
python3 "$WIN/clock_state.py" "$WIN/clock/post.json" >>"$LOG" 2>&1 \
  || log "clock state post-record failed"
python3 - "$WIN/clock/pre.json" "$WIN/clock/post.json" <<'EOF' >>"$LOG" 2>&1 || log "clock pre/post diff check failed"
import json, sys
pre, post = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
c3a = pre["cards"]["card3"]
c3b = post["cards"]["card3"]
assert c3a["force_perf_level"] == c3b["force_perf_level"], \
    f"clock state CHANGED during the window: {c3a['force_perf_level']} -> {c3b['force_perf_level']}"
print(f"clock state unchanged: force={c3a['force_perf_level']} "
      f"(sclk pre {c3a['sclk_active_mhz']} / post {c3b['sclk_active_mhz']}, "
      f"mclk pre {c3a['mclk_active_mhz']} / post {c3b['mclk_active_mhz']} — "
      f"active clocks informational)")
EOF
log "=== window complete: production restored, total $(elapsed_min) min, verdict $VERDICT"
WINDOW_DONE=1
exit 0
