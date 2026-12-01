#!/usr/bin/env bash
# window-nq3.sh - normquant3 card window ([gpu-host]): the fixed soak gate +
# the AGENTS.md s1 deployment for normquant 113c95b7 over live 9a074ca9.
#
# Phases (usage on [gpu-host]):
#   --phase-reverify : host-side G1 capture re-verification (read-only; no
#                      service stop, no swap) - the G1 letter of this
#                      window's equivalence gate (rules.json)
#   --drykill        : trap-29 proof by KILL (stop service, die SIGTERM;
#                      the INT/TERM backstop must restore + verify)
#   --dryfail        : trap-29 proof by FAILURE (deliberate `false`)
#   --phase-soak     : the fixed gate - burn-in restart, 8 interleaved
#                      c4 runs (ctrl-1,var-1,...,ctrl-4,var-4) with a
#                      serve-variant drop-in swap between every run, G2a
#                      3-rep probes riding ctrl-1/var-1, 10 health probes,
#                      then soak_analyze.py computes the verdict
#   --phase-deploy   : ONLY if predeploy_verdict.json verdict == PASS:
#                      backup(+sha sidecar) -> .new + mv -> restart ->
#                      verify -> sanity-32k -> postsoak-1/2 -> keep rule;
#                      any miss -> automatic hash-verified rollback
#
# Traps (trap 29): ERR and INT/TERM backstop restores production -
# service start if stopped (+ undrain), production drop-in restore if the
# variant drop-in is in place, program-file emergency restore from the
# sha-verified nq3 backup if the live program is not the control - then
# verifies a REAL completion before exiting 3.
#
# Every card action is under `timeout`. GPU 1 only. [deploy-root] read-only
# except the authorized program/llm.loom swap in --phase-deploy. Scratch:
# [user-home]/nqwin3 (trap 22). nqwin + nqwin2 are READ-ONLY.
set -Eeuo pipefail

ROOT=[user-home]/nqwin3
WIN=$ROOT/window
STAGING=[user-home]/nqwin        # shared staging: READ-ONLY
REUSE=[user-home]/nqwin2         # normquant2 scratch: pkgs/docs/tools READ-ONLY
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROG=$PROD_PKG/program/llm.loom
PREP=$PROD_PKG/program/prepare.loom
LIVE_SHA=9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504
LIVE_SHA_SIZE=5872660
LIVE_PREP_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
LIVE_PREP_SHA_SIZE=16165
VARIANT_SHA=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
VARIANT_SHA_SIZE=5849037
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
SV=[user-home]/c2/serve-variant.sh
C4=$ROOT/tools/c4_ladder.py
HEALTH=$ROOT/tools/health_probe.py
LOG=$ROOT/logs/window-nq3.log
RUNS=$ROOT/runs
RES=$ROOT/results
BKDIR=$ROOT/sv-backup
RDY=$ROOT/dry-results
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
C4_SHA=572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac
HP_SHA=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
PKGS=$REUSE/pkgs/NORMQ8
DOC=$REUSE/docs/NORMQ8-deploy.json
DEPTH=184000        # soak depth target (~124k actual; trap 26 band)
SANITY_DEPTH=47500  # sanity-32k depth target
ARM=prod            # prod | variant
BK=""               # the deploy backup (phase-deploy)

mkdir -p "$ROOT/logs" "$ROOT/runs" "$ROOT/results" "$RDY" "$BKDIR"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

svc_active() { [ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ]; }

completion_ok() {
  curl -sf --max-time 60 "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":24,"temperature":0.0,"enable_thinking":false}' \
    2>/dev/null | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    m = d["choices"][0]["message"]
    c, r = m.get("content"), m.get("reasoning_content")
    sys.exit(0 if (isinstance(c, str) and c.strip()) or (isinstance(r, str) and r.strip()) else 1)
except Exception:
    sys.exit(1)
' || return 1
  return 0
}

wait_ready() { # 600 s: a cold model load takes ~5 min (G2a journal)
  local ok=0 i
  for i in $(seq 1 120); do
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then ok=1; break; fi
    sleep 5
  done
  [ "$ok" = "1" ]
}

health() { # $1 = label - returns 0 iff healthy
  timeout 240 python3 "$HEALTH" "$RUNS/health_$1.json" >>"$LOG" 2>&1
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$RUNS/health_$1.json"
}

no_new_faults() { # $1 = label - cumulative page faults must not have grown (fail closed)
  timeout 60 python3 - "$RUNS" "$1" <<'EOF'
import json, sys
runs, label = sys.argv[1:3]
try:
    pf0 = json.load(open(f"{runs}/health_pre-deploy.json")).get("page_faults_cum")
    pf1 = json.load(open(f"{runs}/health_{label}.json")).get("page_faults_cum")
except Exception as e:
    print("page faults UNREADABLE (%r) - fail closed" % e)
    sys.exit(1)
print("page faults: pre-deploy=%s %s=%s" % (pf0, label, pf1))
sys.exit(0 if (isinstance(pf0, int) and isinstance(pf1, int) and pf1 <= pf0) else 1)
EOF
}

run_c4() { # $1 = label  $2 = depth target  $3 = timeout
  local label=$1 depth=$2 to=$3 rc=0
  local out="$RUNS/$label.stdout"
  mark "RUN c4 $label (depth target $depth, 4 sessions, 64 decode tokens, temperature 1.0)"
  timeout "$to" python3 "$C4" "$label" "$depth" 64 "$RUNS/$label.json" \
    --temperature 1.0 > "$out" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ] && grep -q PREFIX_CACHE_REFUSED "$out"; then
    mark "RETRY c4 $label (PREFIX_CACHE_REFUSED - instrument defect, one fresh-salt retry)"
    timeout "$to" python3 "$C4" "$label" "$depth" 64 "$RUNS/$label.json" \
      --temperature 1.0 >> "$out" 2>&1 || rc=$?
  fi
  tail -5 "$out" | tee -a "$LOG"
  mark "RUN c4 $label done rc=$rc"
  return $rc
}

report() { # $1 = label
  timeout 60 python3 - "$RUNS/$1.json" <<'EOF' | tee -a "$LOG"
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows") or []
print("  %s: prompt_tokens=%s agg_tok_s=%s wall_s=%s cached_all_zero=%s salt=%s" % (
    d.get("label"), [x.get("prompt_tokens") for x in rows],
    d.get("aggregate_tok_s"), d.get("wall_s"),
    d.get("cached_tokens_all_zero"), d.get("salt")))
EOF
}

verify_production() { # $1 = label
  local label=$1 i
  for i in $(seq 1 120); do
    if svc_active && curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then
      break
    fi
    sleep 5
  done
  if svc_active && completion_ok; then
    mark "$label: production verified active + real completion"
    return 0
  fi
  mark "$label: PRODUCTION NOT VERIFIED - manual intervention required"
  return 1
}

backstop() { # $1 = context - restore production from ANY failure/signal
  local ctx=$1
  if [ -f "$RDY/STOPPED.flag" ]; then
    mark "!! $ctx: STOPPED.flag present - a driver died with the service stopped; starting $SVC"
    timeout 600 sudo -n systemctl start "$SVC" >>"$LOG" 2>&1 || true
    timeout 300 bash -c "cd '$WIN' && python3 -c 'import measure_span as ms; ms.undrain()'" >>"$LOG" 2>&1 || true
  fi
  if [ -f "$BKDIR/10-variant.conf" ] \
     && [ "$(sha "$DROPIN" 2>/dev/null || true)" != "$(sha "$BKDIR/10-variant.conf")" ]; then
    mark "!! $ctx: drop-in differs from the production backup - restoring"
    timeout 900 "$SV" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 || true
  fi
  local p
  p=$(sha "$PROG" 2>/dev/null || true)
  if [ "$p" != "$LIVE_SHA" ]; then
    mark "!! $ctx: live program is $p, not the control - emergency restore"
    local b
    b=$(ls -1t [user-home]/deploy/llm.loom.pre-nq3.* 2>/dev/null | grep -v sha256 | head -1 || true)
    if [ -n "$b" ] && [ "$(sha "$b")" = "$LIVE_SHA" ]; then
      cp -p "$b" "$PROG"
      timeout 600 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || true
    else
      mark "!! $ctx: no sha-verified nq3 backup found - MANUAL INTERVENTION REQUIRED"
    fi
  fi
  verify_production "$ctx backstop" || exit 4
  rm -f "$RDY/STOPPED.flag"
}
trap 'rc=$?; trap - ERR INT TERM; mark "!! trap: window-nq3 failed rc=$rc - backstop"; backstop "trap(rc=$rc)"; exit 3' ERR
trap 'rc=$?; trap - ERR INT TERM; mark "!! trap: window-nq3 signalled rc=$rc - backstop"; backstop "signal(rc=$rc)"; exit 3' INT TERM

fail_restore() { # $1 = stage - explicit failure path: restore + NO_DEPLOY record
  mark "!! FAILURE at $1 - restoring production"
  local stage=$1
  if [ "$ARM" = "variant" ]; then
    timeout 900 "$SV" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 || true
    ARM=prod
  fi
  wait_ready || { mark "RESTORE: service not ready - manual intervention required"; exit 4; }
  local p d pp
  p=$(sha "$PROG"); d=$(sha "$DROPIN"); pp=$(sha "$PREP")
  if [ "$p" = "$LIVE_SHA" ] && [ "$pp" = "$LIVE_PREP_SHA" ] \
     && [ -f "$BKDIR/10-variant.conf" ] && [ "$d" = "$(sha "$BKDIR/10-variant.conf")" ]; then
    health "post-restore" || true
    mark "restored: llm=$p prepare=$pp drop-in==backup active=$(systemctl is-active $SVC)"
  else
    mark "RESTORE VERIFICATION FAILED: llm=$p prepare=$pp drop-in=$d - manual intervention"
    exit 4
  fi
  ( echo '{"window": "normquant3-card-20261128", "stage": "predeploy-soak-v2", "verdict": "NO_DEPLOY", "reasons": ["ladder aborted at: '"$stage"'"], "note": "written by the driver; production restored and hash-verified"}' \
    | python3 -m json.tool > "$RES/predeploy_verdict.json" ) 2>/dev/null || true
  trap - ERR INT TERM
  exit 3
}

# ---------------------------------------------------------------------------
# pre-gates (every phase; read-only)
# ---------------------------------------------------------------------------
pregate() {
  local ph=$1
  mark "=== pregate ($ph) ==="
  python3 - "$WIN/window_pins.json" <<'EOF' || { mark "ABORT: window script pins failed"; exit 2; }
import hashlib, json, os, sys
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
pins = json.load(open(sys.argv[1]))
for name, want in pins.items():
    got = sha(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), name))
    assert got == want, f"window script {name}: {got[:16]} != pinned {want[:16]}"
print("[pregate] window script pins verified:", len(pins))
EOF
  [ "$(sha "$SV")" = "$SV_SHA" ] || { mark "ABORT: serve-variant.sh not the pinned copy"; exit 2; }
  [ "$(sha "$C4")" = "$C4_SHA" ] || { mark "ABORT: c4_ladder.py not the pinned version"; exit 2; }
  [ "$(sha "$HEALTH")" = "$HP_SHA" ] || { mark "ABORT: health_probe.py not the pinned copy"; exit 2; }
  [ "$(sha "$PKGS/program/llm.loom")" = "$VARIANT_SHA" ] \
    || { mark "ABORT: scratch variant llm.loom sha mismatch"; exit 2; }
  [ "$(stat -c %s "$PKGS/program/llm.loom")" = "$VARIANT_SHA_SIZE" ] \
    || { mark "ABORT: scratch variant size mismatch"; exit 2; }
  [ "$(sha "$PKGS/program/prepare.loom")" = "$LIVE_PREP_SHA" ] \
    || { mark "ABORT: scratch prepare is not the live prepare"; exit 2; }
  [ -f "$DOC" ] || { mark "ABORT: deploy doc missing"; exit 2; }
  [ "$(sha "$PROG")" = "$LIVE_SHA" ] || { mark "ABORT: deployed llm.loom is $(sha "$PROG"), expected $LIVE_SHA"; exit 2; }
  [ "$(stat -c %s "$PROG")" = "$LIVE_SHA_SIZE" ] || { mark "ABORT: deployed program size mismatch"; exit 2; }
  [ "$(sha "$PREP")" = "$LIVE_PREP_SHA" ] || { mark "ABORT: deployed prepare.loom is $(sha "$PREP")"; exit 2; }
  [ "$(stat -c %s "$PREP")" = "$LIVE_PREP_SHA_SIZE" ] || { mark "ABORT: deployed prepare size mismatch"; exit 2; }
  [ "$(systemctl is-active "$SVC")" = "active" ] || { mark "ABORT: service not active"; exit 2; }
  completion_ok || { mark "ABORT: baseline completion failed (nothing changed)"; exit 2; }
  if [ ! -f "$BKDIR/10-variant.conf" ]; then
    SV_BACKUP_DIR="$BKDIR" timeout 300 "$SV" backup >>"$LOG" 2>&1 \
      || { mark "ABORT: production drop-in backup failed"; exit 2; }
  fi
  [ "$(sha "$BKDIR/10-variant.conf")" = "$(sha "$DROPIN")" ] \
    || { mark "ABORT: production drop-in changed since its backup"; exit 2; }
  mark "pregate ok: live=$LIVE_SHA prepare=$LIVE_PREP_SHA active=$(systemctl is-active $SVC) pid=$(systemctl show -p ExecMainPID --value $SVC)"
}

PHASE=""
case "${1:-}" in
  --phase-reverify) PHASE=reverify ;;
  --drykill) PHASE=drykill ;;
  --dryfail) PHASE=dryfail ;;
  --phase-soak) PHASE=soak ;;
  --phase-deploy) PHASE=deploy ;;
  *) echo "usage: $0 --phase-reverify|--drykill|--dryfail|--phase-soak|--phase-deploy" >&2; exit 2 ;;
esac

# ---------------------------------------------------------------------------
# --phase-reverify: host-side G1 capture evidence (read-only, no service stop)
# ---------------------------------------------------------------------------
if [ "$PHASE" = "reverify" ]; then
  pregate reverify
  mark "--- Phase reverify: G1 capture re-verification (host-side) ---"
  if timeout 900 python3 "$WIN/reverify_caps.py" "$STAGING" "$WIN/caps_manifest.json" "$RES" 2>&1 | tee -a "$LOG"; then
    mark "=== reverify complete: G1 capture evidence re-verified (ok=true) ==="
    exit 0
  else
    mark "=== reverify complete: CAPTURE EVIDENCE MISMATCH - STOP (rules.json g1_host_side) ==="
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# --drykill / --dryfail: trap-29 proofs (kill a dry run)
# ---------------------------------------------------------------------------
if [ "$PHASE" = "drykill" ] || [ "$PHASE" = "dryfail" ]; then
  pregate "$PHASE"
  mark "--- Phase $PHASE: trap-29 proof - stop, then die mid-window ---"
  timeout 900 bash -c "cd '$WIN' && python3 -c 'import measure_span as ms; ms.stop_service()'" 2>&1 | tee -a "$LOG"
  ts > "$RDY/STOPPED.flag"
  mark "$PHASE: service stopped, STOPPED.flag written; now the driver dies ($([ $PHASE = drykill ] && echo 'via SIGTERM' || echo 'via failed command'))"
  if [ "$PHASE" = "drykill" ]; then
    ( sleep 5; kill -TERM "$$" ) &
    sleep 25
    mark "$PHASE: FALLEN THROUGH - the INT/TERM trap did not fire"
    exit 4
  else
    false
    mark "$PHASE: FALLEN THROUGH - the ERR trap did not fire"
    exit 4
  fi
fi

# ---------------------------------------------------------------------------
# --phase-soak: the fixed gate (4+4 interleaved, paired median, MDE floor)
# ---------------------------------------------------------------------------
if [ "$PHASE" = "soak" ]; then
  pregate soak
  mark "--- Phase soak: burn-in restart (every run starts from a fresh restart of its arm) ---"
  timeout 600 sudo -n systemctl restart "$SVC" || fail_restore "burnin-restart"
  wait_ready || fail_restore "burnin-readiness"
  health "pre" || fail_restore "pre-health"
  mark "burn-in done: service freshly restarted on $LIVE_SHA"

  mark "--- G2a control reps (3x, pinned prompt, riding ctrl-1) ---"
  timeout 600 python3 "$WIN/g2a_probe.py" ctrl "$RUNS" 2>&1 | tee -a "$LOG" \
    || fail_restore "g2a-ctrl"

  for i in 1 2 3 4; do
    # the service must be on production for ctrl-i (it is: burn-in or the
    # previous iteration's restore)
    [ "$ARM" = "prod" ] || fail_restore "arm-state-ctrl-$i"
    mark "--- ctrl-$i (LIVE $LIVE_SHA, depth target $DEPTH -> ~124k actual) ---"
    rc=0; run_c4 "ctrl-$i" "$DEPTH" 500 || rc=$?
    [ "$rc" -eq 0 ] || fail_restore "ctrl-$i"
    report "ctrl-$i"
    health "ctrl-$i" || fail_restore "ctrl-$i-health"

    mark "--- swap to variant (drop-in $PKGS, production files untouched) ---"
    timeout 900 "$SV" deploy "$PKGS" --doc "$DOC" >>"$LOG" 2>&1 \
      || fail_restore "var-$i-swap"
    ARM=variant
    wait_ready || fail_restore "var-$i-readiness"
    p=$(sha "$PROG"); d=$(sha "$DROPIN")
    [ "$d" != "$(sha "$BKDIR/10-variant.conf")" ] || fail_restore "var-$i-dropin-still-production"
    mark "serving variant: llm=$p prepare=$(sha "$PREP") drop-in=$d"

    if [ "$i" = "1" ]; then
      mark "--- G2a variant reps (3x, pinned prompt, riding var-1) ---"
      timeout 600 python3 "$WIN/g2a_probe.py" var "$RUNS" 2>&1 | tee -a "$LOG" \
        || fail_restore "g2a-var"
    fi

    mark "--- var-$i (VARIANT $VARIANT_SHA, depth target $DEPTH -> ~124k actual) ---"
    rc=0; run_c4 "var-$i" "$DEPTH" 500 || rc=$?
    [ "$rc" -eq 0 ] || fail_restore "var-$i"
    report "var-$i"
    health "var-$i" || fail_restore "var-$i-health"

    mark "--- swap back to production (next ctrl is on the live program) ---"
    timeout 900 "$SV" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 \
      || fail_restore "restore-$i"
    ARM=prod
    wait_ready || fail_restore "restore-$i-readiness"
    p=$(sha "$PROG"); d=$(sha "$DROPIN")
    [ "$p" = "$LIVE_SHA" ] || fail_restore "restore-$i-hash"
    [ "$d" = "$(sha "$BKDIR/10-variant.conf")" ] || fail_restore "restore-$i-dropin"
  done

  # the service is on production after the last iteration's restore
  mark "--- final production verification ---"
  p=$(sha "$PROG"); pp=$(sha "$PREP"); d=$(sha "$DROPIN")
  [ "$p" = "$LIVE_SHA" ] || fail_restore "post-restore-hash"
  [ "$pp" = "$LIVE_PREP_SHA" ] || fail_restore "post-restore-prep"
  [ "$d" = "$(sha "$BKDIR/10-variant.conf")" ] || fail_restore "post-restore-dropin"
  health "post-restore" || fail_restore "post-restore-health"
  mark "production restored: llm=$p prepare=$pp healthy"

  mark "--- analyzer (rules.json soak gate, computed) ---"
  if timeout 300 bash -c "cd '$WIN' && python3 soak_analyze.py '$ROOT' '$WIN/rules.json'" 2>&1 | tee -a "$LOG"; then
    mark "=== phase-soak complete: SOAK GATE PASS (production on $LIVE_SHA) - deploy may proceed ==="
    trap - ERR INT TERM
    exit 0
  else
    mark "=== phase-soak complete: SOAK GATE NO_DEPLOY (production on $LIVE_SHA) - see results/predeploy_verdict.json ==="
    trap - ERR INT TERM
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# --phase-deploy: AGENTS.md s1 (only after a PASS verdict)
# ---------------------------------------------------------------------------
rollback() { # $1 = stage
  mark "!! DEGRADED at $1 - rolling back llm.loom"
  cp -p "$BK" "$PROG.rb" && mv "$PROG.rb" "$PROG"
  timeout 600 sudo -n systemctl restart "$SVC"
  wait_ready || { mark "ROLLBACK: service not ready after restart - manual intervention required"; exit 5; }
  local p d
  p=$(sha "$PROG"); d=$(sha "$PREP")
  if [ "$p" = "$LIVE_SHA" ] && [ "$d" = "$LIVE_PREP_SHA" ] \
     && [ -f "$BKDIR/10-variant.conf" ] && [ "$(sha "$DROPIN")" = "$(sha "$BKDIR/10-variant.conf")" ]; then
    health "post-rollback" || true
    mark "rolled back and VERIFIED: llm=$p (=$LIVE_SHA) prepare=$d (untouched) drop-in untouched - rollback file: $BK"
  else
    mark "ROLLBACK VERIFICATION FAILED: llm=$p expected $LIVE_SHA, prepare=$d expected $LIVE_PREP_SHA - manual intervention required"
    exit 5
  fi
  ( python3 - "$RES" "$1" "$BK" <<'EOF'
import json, sys
res, stage, bk = sys.argv[1:4]
verdict = {"window": "normquant3-card-20261128", "stage": "deploy",
           "verdict": "ROLLED_BACK", "failed_at": stage,
           "live_program_after": "9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504",
           "live_prepare_after": "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54",
           "rollback_files": [bk]}
with open(f"{res}/deploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
EOF
  ) | tee -a "$LOG"
  exit 3
}

if [ "$PHASE" = "deploy" ]; then
  pregate deploy
  # --- gate: the pre-deploy verdict must be PASS (analyzer-computed) ---
  timeout 60 python3 - "$RES" <<'EOF' || { mark "ABORT: preconditions not met (predeploy verdict)"; exit 2; }
import json, sys
p = json.load(open(f"{sys.argv[1]}/predeploy_verdict.json"))
assert p.get("verdict") == "PASS", "predeploy verdict is %r: %s" % (p.get("verdict"), p.get("reasons"))
print("gates: predeploy PASS (m=%s, MDE=%.4f, floor_post=%s tok/s)" % (
    p.get("median_ratio_m"), p.get("mde"), p.get("floor_post_tok_s")))
EOF
  SRC=$PKGS/program/llm.loom
  [ "$(sha "$SRC")" = "$VARIANT_SHA" ] || { mark "ABORT: deploy source sha $(sha "$SRC") != $VARIANT_SHA"; exit 2; }
  [ "$(stat -c %s "$SRC")" = "$VARIANT_SHA_SIZE" ] || { mark "ABORT: deploy source size mismatch"; exit 2; }
  mark "pins ok (source $VARIANT_SHA/$VARIANT_SHA_SIZE; prepare stays $LIVE_PREP_SHA)"

  DROPIN_SHA=$(sha "$DROPIN")
  level=$(cat /sys/class/drm/card3/device/power_dpm_force_performance_level 2>/dev/null || echo unknown)
  mark "pre: llm=$(sha "$PROG") prepare=$(sha "$PREP") clock_state=$level pid=$(systemctl show -p ExecMainPID --value "$SVC") active=$(systemctl is-active "$SVC")"
  health "pre-deploy" || { mark "ABORT: baseline health unhealthy - nothing changed"; exit 2; }

  # --- backup (with sha sidecar) ---
  mkdir -p [user-home]/deploy
  BK=[user-home]/deploy/llm.loom.pre-nq3.$(date -u +%Y%m%dT%H%M%SZ)
  cp -p "$PROG" "$BK" || { mark "ABORT: backup copy failed"; exit 2; }
  ( cd "$(dirname "$BK")" && sha256sum "$(basename "$BK")" > "$(basename "$BK").sha256" )
  [ "$(sha "$BK")" = "$LIVE_SHA" ] || { mark "ABORT: backup sha mismatch"; exit 2; }
  mark "backup: $BK (sha $LIVE_SHA)"

  # --- install (.new + mv, atomic; llm.loom ONLY, no restart in between) ---
  cp "$SRC" "$PROG.new" || { mark "ABORT: copy to .new failed"; exit 2; }
  [ "$(sha "$PROG.new")" = "$VARIANT_SHA" ] || { rm -f "$PROG.new"; mark "ABORT: .new sha mismatch"; exit 2; }
  mv "$PROG.new" "$PROG" || { mark "ABORT: mv failed"; exit 2; }
  [ "$(sha "$PROG")" = "$VARIANT_SHA" ] || rollback "install"
  [ "$(sha "$PREP")" = "$LIVE_PREP_SHA" ] || rollback "install-prep-changed"
  mark "installed: llm=$(sha "$PROG") size=$(stat -c %s "$PROG") prepare=$(sha "$PREP") (untouched)"

  # --- restart + verify ---
  timeout 600 sudo -n systemctl restart "$SVC" || rollback "restart"
  wait_ready || rollback "readiness"
  health "soak-0" || rollback "soak-0"
  no_new_faults "soak-0" || rollback "soak-0-faults"
  mark "deployed and healthy: llm=$(sha "$PROG") prepare=$(sha "$PREP") pid=$(systemctl show -p ExecMainPID --value "$SVC")"

  # --- throughput sanity (~32k, 4 sessions) ---
  rc=0; run_c4 sanity-32k "$SANITY_DEPTH" 500 || rc=$?
  [ "$rc" -eq 0 ] || rollback "sanity-32k"
  report sanity-32k
  health "sanity" || rollback "sanity-health"
  no_new_faults "sanity" || rollback "sanity-faults"

  # --- post-deploy soak: two consecutive four-session runs at ~124k ---
  for r in 1 2; do
    mark "--- post-deploy soak run $r (depth target $DEPTH -> ~124k actual, no restart between) ---"
    rc=0; run_c4 "postsoak-$r" "$DEPTH" 500 || rc=$?
    [ "$rc" -eq 0 ] || rollback "postsoak-$r"
    report "postsoak-$r"
    health "postsoak-$r" || rollback "postsoak-$r-health"
    no_new_faults "postsoak-$r" || rollback "postsoak-$r-faults"
  done

  # --- keep rule (rules.json soak.keep_rule; floor from the analyzer) ---
  timeout 120 python3 - "$ROOT" <<'EOF' || { stage="keep-rule"; rollback "$stage"; }
import json, sys
root = sys.argv[1]
def jget(path, key=None):
    try:
        d = json.load(open(path))
        return d.get(key) if key else d
    except Exception:
        return None
def agg(label):
    return jget(f"{root}/runs/{label}.json", "aggregate_tok_s")
def pf(label):
    return jget(f"{root}/runs/health_{label}.json", "page_faults_cum")
def healthy(label):
    v = jget(f"{root}/runs/health_{label}.json", "healthy")
    return v is True
pre = jget(f"{root}/results/predeploy_verdict.json")
if pre is None or pre.get("verdict") != "PASS":
    print("keep-rule: predeploy verdict missing or not PASS - fail closed")
    sys.exit(1)
a_floor = pre["floor_post_tok_s"]
s1, s2 = agg("postsoak-1"), agg("postsoak-2")
pf0 = pf("pre-deploy")
ok_faults = isinstance(pf0, int) and all(
    isinstance(pf(l), int) and pf(l) <= pf0
    for l in ("soak-0", "sanity", "postsoak-1", "postsoak-2"))
ok_health = all(healthy(l) for l in
                ("pre", "pre-deploy", "soak-0", "sanity", "postsoak-1", "postsoak-2"))
print("keep-rule: post-1=%s post-2=%s floor_post=%s (0.95 x median(var)) faults_ok=%s health_ok=%s"
      % (s1, s2, a_floor, ok_faults, ok_health))
sys.exit(0 if (s1 is not None and s2 is not None and s1 >= a_floor
               and s2 >= a_floor and ok_faults and ok_health) else 1)
EOF

  # --- drop-in untouched + prepare untouched + success ---
  [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || rollback "dropin-changed"
  [ "$(sha "$PREP")" = "$LIVE_PREP_SHA" ] || rollback "prepare-changed"
  timeout 120 python3 - "$ROOT" <<EOF | tee -a "$LOG"
import json, sys
root = sys.argv[1]
def jget(path, key=None):
    d = json.load(open(path))
    return d.get(key) if key else d
def agg(label):
    return jget(f"{root}/runs/{label}.json", "aggregate_tok_s")
def healthy(label):
    return jget(f"{root}/runs/health_{label}.json", "healthy") is True
def pf(label):
    return jget(f"{root}/runs/health_{label}.json", "page_faults_cum")
p = jget(f"{root}/results/predeploy_verdict.json")
verdict = {
    "window": "normquant3-card-20261128",
    "stage": "deploy",
    "verdict": "DEPLOYED",
    "live_program": "$VARIANT_SHA",
    "live_prepare": "$LIVE_PREP_SHA",
    "deploy_scope": "program/llm.loom only (prepare.loom asserted byte-identical)",
    "rollback_files": ["$BK"],
    "soak_gate": {
        "median_ratio_m": p["median_ratio_m"], "mde": p["mde"],
        "iqr_r": p["iqr_r"], "floor_ratio": p["floor_ratio"],
        "floor_tok_s": p["floor_tok_s"], "resolution": p["resolution"],
        "measurably_faster": p["measurably_faster"],
        "controls_tok_s": p["controls_tok_s"],
        "variant_tok_s": p["variant_tok_s"],
        "pairs": p["pairs"], "g2a": p["g2a"],
    },
    "sanity_agg_tok_s": agg("sanity-32k"),
    "postsoak-1_agg_tok_s": agg("postsoak-1"),
    "postsoak-2_agg_tok_s": agg("postsoak-2"),
    "floor_post_tok_s": p["floor_post_tok_s"],
    "page_faults": {l: pf(l) for l in
                    ("pre-deploy", "soak-0", "sanity", "postsoak-1", "postsoak-2")},
    "healths": {l: healthy(l) for l in
                ("pre", "pre-deploy", "soak-0", "sanity", "postsoak-1", "postsoak-2")},
    "dropin_untouched": True,
}
with open(f"{root}/results/deploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
print("deploy verdict:", json.dumps(verdict, indent=1))
EOF
  mark "DEPLOY OK + KEEP RULE MET - live is now $VARIANT_SHA + $LIVE_PREP_SHA; rollback file: $BK"
  mark "=== phase-deploy complete ==="
  trap - ERR INT TERM
  exit 0
fi
