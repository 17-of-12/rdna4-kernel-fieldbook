#!/usr/bin/env bash
# deploy_soak2.sh — deploy bundle+moe_pad to the Inkling card and soak it.
# RUN ON [gpu-host], ONLY after analyze_moepad2.py returns a WIN verdict for
# window moepad2-win-20261126 (pre-registered in README.md; AGENTS.md §1
# deployment clause). GPU 1 only; [deploy-root] written only at the program
# file. Any verification failure -> automatic rollback to the backup.
set -uo pipefail

WIN=[user-home]/c2/moepad2-win-20261126
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROG=$PKG/program/llm.loom
WANT=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
WANT_SIZE=5812454
OLD=8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
OLD_SIZE=5812011
SRC=$WIN/deploy_src/llm.bundle.moepad.loom
C4=[user-home]/c2/c4_ladder.py
HEALTH=$WIN/health_probe.py
C4_SHA=af3cfadb762fbf73189a0620728777aa1f8779020b3f7fb872f3b21a2a8b05b5
HEALTH_SHA=d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6
BK=[user-home]/deploy/llm.loom.pre-moepad.$(date -u +%Y%m%dT%H%M%SZ)
LOG=$WIN/deploy_soak.log
mkdir -p "$WIN/runs" "$WIN/deploy_src"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

mark "=== deploy_soak2 start (WIN-authorized: bundle+moe_pad $WANT) ==="

# --- pins -------------------------------------------------------------------
[ "$(sha "$C4")" = "$C4_SHA" ] || { mark "ABORT: c4_ladder.py sha $(sha "$C4") != $C4_SHA"; exit 2; }
[ "$(sha "$HEALTH")" = "$HEALTH_SHA" ] || { mark "ABORT: health_probe.py sha mismatch"; exit 2; }
[ -f "$SRC" ] || { mark "ABORT: deploy source missing: $SRC (regenerate on [ci-host]: ./tools/c2/reproduce_program.sh tmp/reproduce moe_pad, transfer here)"; exit 2; }
[ "$(sha "$SRC")" = "$WANT" ] || { mark "ABORT: deploy source sha $(sha "$SRC") != $WANT"; exit 2; }
[ "$(stat -c %s "$SRC")" = "$WANT_SIZE" ] || { mark "ABORT: deploy source size mismatch"; exit 2; }
mark "pins ok (source $WANT, $WANT_SIZE B)"

rollback() { # $1 = stage
  mark "!! DEGRADED at $1 — rolling back to $BK"
  cp -p "$BK" "$PROG.rb" && mv "$PROG.rb" "$PROG"
  sudo -n systemctl restart "$SVC"
  wait_ready
  health "post-rollback"
  mark "rolled back: program=$(sha "$PROG") active=$(systemctl is-active "$SVC") — rollback file was $BK"
  exit 3
}

wait_ready() {
  local ok=0
  for i in $(seq 1 60); do
    sleep 5
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then ok=1; break; fi
  done
  [ "$ok" = 1 ] || return 1
  return 0
}

health() { # $1 = label — returns 0 iff healthy
  python3 "$HEALTH" "$WIN/runs/health_$1.json" >>"$LOG" 2>&1
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$WIN/runs/health_$1.json"
}

run_c4() { # $1 = label  $2 = depth target — returns c4 rc
  local label=$1 depth=$2 rc=0
  local out="$WIN/runs/$label.stdout"
  mark "RUN c4 $label (depth target $depth, 4 sessions, 64 decode tokens, temperature 1.0)"
  timeout 500 python3 "$C4" "$label" "$depth" 64 "$WIN/runs/$label.json" \
    --temperature 1.0 > "$out" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ] && grep -q PREFIX_CACHE_REFUSED "$out"; then
    mark "RETRY c4 $label (PREFIX_CACHE_REFUSED — instrument defect, one fresh-salt retry)"
    timeout 500 python3 "$C4" "$label" "$depth" 64 "$WIN/runs/$label.json" \
      --temperature 1.0 >> "$out" 2>&1 || rc=$?
  fi
  tail -5 "$out" | tee -a "$LOG"
  mark "RUN c4 $label done rc=$rc"
  return $rc
}

# --- pre-deploy state ---------------------------------------------------------
cur=$(sha "$PROG"); cursize=$(stat -c %s "$PROG")
mark "pre: program=$cur size=$cursize pid=$(systemctl show -p ExecMainPID --value "$SVC") active=$(systemctl is-active "$SVC")"
[ "$cur" = "$OLD" ] || { mark "ABORT: deployed program is $cur, expected pre-deploy $OLD — nothing changed"; exit 2; }
[ "$cursize" = "$OLD_SIZE" ] || { mark "ABORT: deployed program size $cursize != $OLD_SIZE"; exit 2; }
[ "$(systemctl is-active "$SVC")" = "active" ] || { mark "ABORT: service not active"; exit 2; }
health "pre-deploy" || { mark "ABORT: baseline health unhealthy — nothing changed"; exit 2; }
mark "pre: production on $OLD, healthy"

# --- backup (with sha sidecar) ------------------------------------------------
cp -p "$PROG" "$BK" || { mark "ABORT: backup copy failed"; exit 2; }
( cd "$(dirname "$BK")" && sha256sum "$(basename "$BK")" > "$(basename "$BK").sha256" )
[ "$(sha "$BK")" = "$OLD" ] || { mark "ABORT: backup sha mismatch"; exit 2; }
mark "backup: $BK (sha $OLD, sidecar written)"

# --- install (.new + mv, atomic) ----------------------------------------------
cp "$SRC" "$PROG.new" || { mark "ABORT: copy to .new failed"; exit 2; }
[ "$(sha "$PROG.new")" = "$WANT" ] || { rm -f "$PROG.new"; mark "ABORT: .new sha mismatch"; exit 2; }
mv "$PROG.new" "$PROG" || { mark "ABORT: mv failed"; exit 2; }
[ "$(sha "$PROG")" = "$WANT" ] || rollback "install"
mark "installed: program=$(sha "$PROG") size=$(stat -c %s "$PROG")"

sudo -n systemctl restart "$SVC" || rollback "restart"
wait_ready || rollback "readiness"
health "soak-0" || rollback "soak-0"
mark "deployed and healthy: program=$(sha "$PROG")"

# --- throughput sanity (~32k) -------------------------------------------------
rc=0; run_c4 sanity-32k 47500 || rc=$?
[ "$rc" -eq 0 ] || rollback "sanity-32k"
health "sanity" || rollback "sanity-health"

# --- soak: two consecutive four-session runs at ~124k (trap 26: NOT ~84k) -----
for r in 1 2; do
  mark "--- soak run $r (depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "soak-$r" 184000 || rc=$?
  [ "$rc" -eq 0 ] || rollback "soak-$r"
  python3 - "$WIN/runs/soak-$r.json" <<'EOF' | tee -a "$LOG"
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows") or []
print("  prompt_tokens=%s  agg_tok_s=%s  wall_s=%s  cached_all_zero=%s" % (
    [x.get("prompt_tokens") for x in rows], d.get("aggregate_tok_s"),
    d.get("wall_s"), d.get("cached_tokens_all_zero")))
EOF
  health "soak-$r" || rollback "soak-$r-health"
done

# --- success -------------------------------------------------------------------
python3 - "$WIN" <<'EOF' | tee -a "$LOG"
import json, sys
w = sys.argv[1]
for label in ("sanity", "soak-1", "soak-2"):
    p = f"{w}/runs/health_{label}.json"
    try:
        h = json.load(open(p))
        print("health %s: models=%s completion=%s vram=%s page_faults_cum=%s pid=%s" % (
            label, h.get("model_ids"), h.get("completion_http"),
            h.get("vram_used_b"), h.get("page_faults_cum"), h.get("ExecMainPID")))
    except Exception as e:
        print("health %s: MISSING (%s)" % (label, e))
EOF
mark "DEPLOY OK + SOAK PASSED — new program $WANT; rollback file: $BK (sha $OLD)"
mark "=== deploy_soak2 complete ==="
