#!/usr/bin/env bash
# predeploy_headp40.sh — same-session A control + headp40 pre-deploy soak
# ([gpu-host]). RUN ON [gpu-host], after setup_headp40.sh AND a PASS kl_verdict.json.
#
# Ladder (pre-registered in README.md + rules.json):
#   Phase 1: A control on the LIVE production program (untouched):
#            health, ctrl-1, ctrl-2 - two CONSECUTIVE four-session runs at
#            depth target 184000 (~124k actual, trap 26), health after each,
#            no restart between.
#   Phase 2: headp40 variant from the scratch package via the serve-variant
#            drop-in (the [deploy-root] package files are NOT touched):
#            health, pre-1, pre-2 - two consecutive four-session ~124k runs,
#            health after each, no restart between - then restore production
#            and verify both program files by hash.
#   Rule: pre-1 and pre-2 aggregate tok/s each >= 0.98 x
#         min(agg(ctrl-1), agg(ctrl-2))  (the same-session live floor -
#         clock state is not cross-session comparable) AND every health
#         probe healthy. Any miss: NO DEPLOY, production restored.
#
# Trap 29: every card action is under `timeout`; an ERR trap restores the
# production drop-in (serve-variant restore from the sha-verified backup),
# re-verifies both program files by hash, and exits 3.

set -Eeuo pipefail

C2=[user-home]/c2
ROOT=[user-home]/headp40-deploy
WIN=$ROOT
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PROD_PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROD_PROG=$PROD_PKG/program/llm.loom
PROD_PREP=$PROD_PKG/program/prepare.loom
LIVE_SHA=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
LIVE_PREP_SHA=885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7
VARIANT_SHA=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
PREP_VARIANT_SHA=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
FLOOR_FACTOR=0.98
C4=$ROOT/tools/c4_ladder.py
HEALTH=$ROOT/tools/health_probe.py
LOG=$ROOT/logs/predeploy.log
RUNS=$ROOT/runs
BKDIR=$ROOT/sv-backup
SV=$C2/serve-variant.sh
SV_SHA=3ea27f298e16a5bdd8758e9325d4f17232ff8c2adc3379c56a5f86041b7d8631
SV_BACKUP_DIR="$BKDIR"  # backup location for this window (NOT the shared [user-home]/c2/serve-variant-backup provenance dir)
mkdir -p "$RUNS"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
ARM_DEPLOYED=0

restore_production() { # $1 = stage
  mark "!! FAILURE at $1 - restoring production drop-in"
  if [ "$ARM_DEPLOYED" = "1" ]; then
    timeout 900 "$SV" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 \
      || { mark "RESTORE FAILED - manual intervention required"; exit 4; }
  fi
  for i in $(seq 1 60); do
    sleep 5
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then break; fi
  done
  local p d
  p=$(sha "$PROD_PROG"); d=$(sha /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)
  pp=$(sha "$PROD_PREP")
  if [ "$p" = "$LIVE_SHA" ] && [ "$pp" = "$LIVE_PREP_SHA" ] && [ "$d" = "$(sha "$BKDIR/10-variant.conf")" ]; then
    mark "restored: llm=$p prepare=$pp drop-in==backup active=$(systemctl is-active $SVC)"
  else
    mark "RESTORE VERIFICATION FAILED: llm=$p prepare=$pp drop-in=$d - manual intervention"
    exit 4
  fi
  health "post-restore" || true
  exit 3
}
trap 'restore_production "trap(rc=$?)"' ERR

wait_ready() {
  local ok=0
  for i in $(seq 1 60); do
    sleep 5
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then ok=1; break; fi
  done
  [ "$ok" = 1 ] || return 1
  return 0
}

health() { # $1 = label - returns 0 iff healthy
  python3 "$HEALTH" "$RUNS/health_$1.json" >>"$LOG" 2>&1
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$RUNS/health_$1.json"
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
  python3 - "$RUNS/$1.json" <<'EOF' | tee -a "$LOG"
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows") or []
print("  %s: prompt_tokens=%s agg_tok_s=%s wall_s=%s cached_all_zero=%s" % (
    d.get("label"), [x.get("prompt_tokens") for x in rows],
    d.get("aggregate_tok_s"), d.get("wall_s"), d.get("cached_tokens_all_zero")))
EOF
}

mark "=== predeploy_headp40 start (factor $FLOOR_FACTOR, same-session live floor) ==="

# --- gates: KL verdict PASS + compile gate + pins + production state ------------
python3 - "$ROOT" <<'EOF' || { mark "ABORT: KL gate not PASS - nothing may be deployed"; exit 2; }
import json, sys
w = sys.argv[1]
v = json.load(open(f"{w}/results/kl_verdict.json"))
if v.get("verdict") != "PASS":
    print("kl verdict:", v.get("verdict"), v.get("reason", ""), file=sys.stderr)
    sys.exit(1)
print("gate: KL verdict PASS (floor", v["floor_A1vsA2"]["kl_mean"],
      "cand kl_mean", v["candidate_A1vsB1"]["kl_mean"], ")")
EOF
python3 - "$ROOT" <<'EOF' || { mark "ABORT: compile gate not ok"; exit 2; }
import json, sys
g = json.load(open(f"{sys.argv[1]}/results/compile-gate.json"))
if not g.get("identical"):
    sys.exit(1)
print("gate: compile gate ok (p40 HSACO byte-identical)", g["live_hsaco_sha256"][:12])
EOF
[ "$(sha "$SV")" = "$SV_SHA" ] || { mark "ABORT: serve-variant.sh not the pinned copy"; exit 2; }
[ "$(sha "$C4")" = "572d764fbaced4dc852cb1edf0823af4ed6ce503756797f987ba8fa32b9607ac" ] \
  || { mark "ABORT: c4_ladder.py not the pinned patched version"; exit 2; }
[ "$(sha "$HEALTH")" = "d02a8082e2636b93c3dc7a03ba1be9d59cb0642b4e1a3942d321f6390bc565a6" ] \
  || { mark "ABORT: health_probe.py not the pinned copy"; exit 2; }
[ "$(sha "$ROOT/pkgs/HEADP40/program/llm.loom")" = "$VARIANT_SHA" ] \
  || { mark "ABORT: scratch package llm.loom sha mismatch"; exit 2; }
[ "$(sha "$ROOT/pkgs/HEADP40/program/prepare.loom")" = "$PREP_VARIANT_SHA" ] \
  || { mark "ABORT: scratch package prepare.loom sha mismatch"; exit 2; }
[ -f "$ROOT/docs/HEADP40-deploy.json" ] || { mark "ABORT: deploy doc missing"; exit 2; }
mark "pins ok"

cur=$(sha "$PROD_PROG"); cprep=$(sha "$PROD_PREP")
level=$(cat /sys/class/drm/card3/device/power_dpm_force_performance_level)
mark "pre: llm=$cur prepare=$cprep clock_state=$level active=$(systemctl is-active $SVC) pid=$(systemctl show -p ExecMainPID --value $SVC)"
[ "$cur" = "$LIVE_SHA" ] || { mark "ABORT: deployed llm.loom is $cur, expected $LIVE_SHA"; exit 2; }
[ "$cprep" = "$LIVE_PREP_SHA" ] || { mark "ABORT: deployed prepare.loom is $cprep, expected $LIVE_PREP_SHA"; exit 2; }
[ "$(systemctl is-active "$SVC")" = "active" ] || { mark "ABORT: service not active"; exit 2; }
health "pre" || { mark "ABORT: baseline health unhealthy - nothing changed"; exit 2; }
mark "pre: production on $LIVE_SHA + $LIVE_PREP_SHA, healthy (clock $level)"

# --- Phase 1: A control (live production program, same session) ------------------
for r in 1 2; do
  mark "--- A control run $r (LIVE $LIVE_SHA, depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "ctrl-$r" 184000 500 || rc=$?
  [ "$rc" -eq 0 ] || restore_production "ctrl-$r"
  report "ctrl-$r"
  health "ctrl-$r" || restore_production "ctrl-$r-health"
done

# --- Phase 2: variant pre-deploy soak (scratch package, drop-in) ------------------
mkdir -p "$BKDIR"
if [ -f "$BKDIR/10-variant.conf" ] && [ "$(sha "$BKDIR/10-variant.conf")" = "$(sha /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)" ]; then
  mark "reusing existing production drop-in backup ($BKDIR/10-variant.conf, matches current)"
else
  SV_BACKUP_DIR="$BKDIR" timeout 300 "$SV" backup >>"$LOG" 2>&1 || { mark "ABORT: production drop-in backup failed"; exit 2; }
fi
timeout 900 "$SV" deploy "$ROOT/pkgs/HEADP40" --doc "$ROOT/docs/HEADP40-deploy.json" >>"$LOG" 2>&1 \
  || { mark "ABORT: serve-variant deploy failed"; exit 2; }
ARM_DEPLOYED=1
wait_ready || restore_production "readiness"
health "pre-0" || restore_production "pre-0"
mark "serving variant: scratch llm=$(sha "$ROOT/pkgs/HEADP40/program/llm.loom") prepare=$(sha "$ROOT/pkgs/HEADP40/program/prepare.loom")"

for r in 1 2; do
  mark "--- pre-deploy soak run $r (depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "pre-$r" 184000 500 || rc=$?
  [ "$rc" -eq 0 ] || restore_production "pre-$r"
  report "pre-$r"
  health "pre-$r" || restore_production "pre-$r-health"
done

# --- restore production -----------------------------------------------------------
timeout 900 "$SV" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 \
  || restore_production "final-restore"
ARM_DEPLOYED=0
wait_ready || restore_production "post-restore-readiness"
p=$(sha "$PROD_PROG"); pp=$(sha "$PROD_PREP")
[ "$p" = "$LIVE_SHA" ] || restore_production "post-restore-hash"
[ "$pp" = "$LIVE_PREP_SHA" ] || restore_production "post-restore-prep"
health "post-restore" || restore_production "post-restore-health"
trap - ERR
mark "production restored: llm=$p prepare=$pp healthy"

# --- verdict (pre-registered rule) --------------------------------------------------
if python3 - "$ROOT" <<EOF | tee -a "$LOG"
import json, sys, os
w = sys.argv[1]
def agg(label):
    d = json.load(open(f"{w}/runs/{label}.json"))
    return d.get("aggregate_tok_s")
def healthy(label):
    return bool(json.load(open(f"{w}/runs/health_{label}.json")).get("healthy"))
ctrl1, ctrl2 = agg("ctrl-1"), agg("ctrl-2")
pre1, pre2 = agg("pre-1"), agg("pre-2")
a_floor = $FLOOR_FACTOR * min(ctrl1, ctrl2)
healths = {l: healthy(l) for l in ("pre", "ctrl-1", "ctrl-2", "pre-0", "pre-1", "pre-2", "post-restore")}
ok_health = all(healths.values())
ok_soak = (pre1 is not None and pre2 is not None
           and pre1 >= a_floor and pre2 >= a_floor)
verdict = {
    "window": "headp40-deploy-20261128",
    "stage": "predeploy-soak",
    "program": "$VARIANT_SHA",
    "prepare": "$PREP_VARIANT_SHA",
    "floor_rule": "pre-1, pre-2 >= 0.98 * min(agg(ctrl-1), agg(ctrl-2)) - same-session live",
    "floor_factor": $FLOOR_FACTOR,
    "ctrl-1_agg_tok_s": ctrl1,
    "ctrl-2_agg_tok_s": ctrl2,
    "a_floor_tok_s": a_floor,
    "pre-1_agg_tok_s": pre1,
    "pre-2_agg_tok_s": pre2,
    "healths": healths,
    "ok_health": ok_health,
    "ok_soak_floor": ok_soak,
}
with open(f"{w}/results/predeploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1)
    fh.write("\n")
print("predeploy verdict:", json.dumps(verdict))
sys.exit(0 if (ok_health and ok_soak) else 1)
EOF
then
  mark "=== predeploy_headp40 complete: OK (production back on $LIVE_SHA) - deploy may proceed ==="
  exit 0
else
  mark "=== predeploy_headp40 complete: FLOOR/HEALTH RULE NOT MET - NO DEPLOY (production back on $LIVE_SHA) ==="
  exit 1
fi
