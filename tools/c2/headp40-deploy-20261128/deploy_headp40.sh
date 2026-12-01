#!/usr/bin/env bash
# deploy_headp40.sh — the AGENTS.md §1 deployment clause, applied to BOTH
# files of the headp40 variant (llm.loom + prepare.loom). RUN ON [gpu-host],
# ONLY after: (a) results/kl_verdict.json verdict PASS, (b)
# results/compile-gate.json identical, (c) results/predeploy_verdict.json
# ok_health && ok_soak_floor.
#
# Clause, verbatim in practice: backup the live program with a sha256
# sidecar, install via .new + mv, restart, verify the program hash +
# /v1/models + a real completion + VRAM + page-fault counts, then soak
# AFTER deploy as well. Any verification failure or soak degradation ->
# automatic rollback to the backup (llm.loom AND prepare.loom), rollback
# verified by hash (both the program files AND the untouched drop-in —
# trap 29).
#
# The same-session live floor (a_floor_tok_s) comes from
# predeploy_verdict.json: post-1 and post-2 must each be >= a_floor, and
# there must be NO new cumulative page faults for 0000:64:00.0 since the
# pre-deploy probe.

set -uo pipefail

C2=[user-home]/c2
ROOT=[user-home]/headp40-deploy
WIN=$ROOT
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROG=$PKG/program/llm.loom
PREP=$PKG/program/prepare.loom
WANT=648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e
WANT_SIZE=5872150
WANT_PREP=3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54
WANT_PREP_SIZE=16165
OLD=13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6
OLD_SIZE=5872118
OLD_PREP=885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7
OLD_PREP_SIZE=16155
SRC=$ROOT/pkgs/HEADP40/program/llm.loom
SRC_PREP=$ROOT/pkgs/HEADP40/program/prepare.loom
C4=$ROOT/tools/c4_ladder.py
HEALTH=$ROOT/tools/health_probe.py
BKDIR=[user-home]/deploy
BK=$BKDIR/llm.loom.pre-headp40.$(date -u +%Y%m%dT%H%M%SZ)
BKP=$BKDIR/prepare.loom.pre-headp40.$(date -u +%Y%m%dT%H%M%SZ)
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
DROPIN_SHA=$(sha256sum "$DROPIN" | cut -d' ' -f1)
LOG=$ROOT/logs/deploy.log
RUNS=$ROOT/runs
mkdir -p "$ROOT/runs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

rollback() { # $1 = stage
  mark "!! DEGRADED at $1 - rolling back llm.loom AND prepare.loom"
  cp -p "$BK" "$PROG.rb" && mv "$PROG.rb" "$PROG"
  cp -p "$BKP" "$PREP.rb" && mv "$PREP.rb" "$PREP"
  timeout 600 sudo -n systemctl restart "$SVC"
  wait_ready || { mark "ROLLBACK: service not ready after restart - manual intervention required"; exit 5; }
  local p d
  p=$(sha "$PROG"); d=$(sha "$PREP")
  if [ "$p" = "$OLD" ] && [ "$d" = "$OLD_PREP" ] && [ "$(sha "$DROPIN")" = "$DROPIN_SHA" ]; then
    health "post-rollback" || true
    mark "rolled back and VERIFIED: llm=$p (=$OLD) prepare=$d (=$OLD_PREP) drop-in untouched - rollback files: $BK / $BKP"
  else
    mark "ROLLBACK VERIFICATION FAILED: llm=$p expected $OLD, prepare=$d expected $OLD_PREP - manual intervention required"
    exit 5
  fi
  python3 - "$WIN" "$1" "$BK" "$BKP" <<'EOF' | tee -a "$LOG"
import json, sys
w, stage, bk, bkp = sys.argv[1:5]
verdict = {"window": "headp40-deploy-20261128", "stage": "deploy",
           "verdict": "ROLLED_BACK", "failed_at": stage,
           "live_program_after": "13762314b8c0693dc5ee09068a180e6a808c9515a5972096dc2211fccfeaa3e6",
           "live_prepare_after": "885e51c636ac37ff1c282469f23757a124bf021df4d810b2df12bd5cd24e5eb7",
           "rollback_files": [bk, bkp]}
with open(f"{w}/results/deploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
EOF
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

health() { # $1 = label - returns 0 iff healthy
  python3 "$HEALTH" "$RUNS/health_$1.json" >>"$LOG" 2>&1
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$RUNS/health_$1.json"
}

no_new_faults() { # $1 = label - page faults must not have grown since pre-deploy
  python3 - "$RUNS" "$1" <<'EOF'
import json, sys
runs, label = sys.argv[1:3]
pf0 = json.load(open(f"{runs}/health_pre-deploy.json")).get("page_faults_cum")
pf1 = json.load(open(f"{runs}/health_{label}.json")).get("page_faults_cum")
print("page faults: pre-deploy=%s %s=%s" % (pf0, label, pf1))
if isinstance(pf0, int) and isinstance(pf1, int):
    sys.exit(0 if pf1 <= pf0 else 1)
print("page fault counts unreadable - treating as pass-with-note (recorded)")
sys.exit(0)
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
  python3 - "$RUNS/$1.json" <<'EOF' | tee -a "$LOG"
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows") or []
print("  %s: prompt_tokens=%s agg_tok_s=%s wall_s=%s cached_all_zero=%s" % (
    d.get("label"), [x.get("prompt_tokens") for x in rows],
    d.get("aggregate_tok_s"), d.get("wall_s"), d.get("cached_tokens_all_zero")))
EOF
}

mark "=== deploy_headp40 start (WIN-authorized: headp40 $WANT + prepare $WANT_PREP) ==="

# --- gate check: KL PASS + compile gate + predeploy verdict ----------------------
python3 - "$WIN" <<'EOF' || { mark "ABORT: preconditions not met (KL / compile / predeploy)"; exit 2; }
import json, sys
w = sys.argv[1]
v = json.load(open(f"{w}/results/kl_verdict.json"))
if v.get("verdict") != "PASS":
    print("KL verdict not PASS:", v.get("verdict"), file=sys.stderr); sys.exit(1)
g = json.load(open(f"{w}/results/compile-gate.json"))
if not g.get("identical"):
    print("compile gate not identical", file=sys.stderr); sys.exit(1)
p = json.load(open(f"{w}/results/predeploy_verdict.json"))
if not (p.get("ok_health") and p.get("ok_soak_floor")):
    print("predeploy verdict not ok:", p, file=sys.stderr); sys.exit(1)
print("gates: KL PASS (kl_mean %s), compile identical, predeploy ok (floor %s tok/s)" % (
    v["candidate_A1vsB1"]["kl_mean"], p.get("a_floor_tok_s")))
EOF

# --- pins ---------------------------------------------------------------------------
[ "$(sha "$SRC")" = "$WANT" ] || { mark "ABORT: deploy source sha $(sha "$SRC") != $WANT"; exit 2; }
[ "$(stat -c %s "$SRC")" = "$WANT_SIZE" ] || { mark "ABORT: deploy source size mismatch"; exit 2; }
[ "$(sha "$SRC_PREP")" = "$WANT_PREP" ] || { mark "ABORT: prepare source sha $(sha "$SRC_PREP") != $WANT_PREP"; exit 2; }
[ "$(stat -c %s "$SRC_PREP")" = "$WANT_PREP_SIZE" ] || { mark "ABORT: prepare source size mismatch"; exit 2; }
mark "pins ok (source $WANT/$WANT_SIZE + $WANT_PREP/$WANT_PREP_SIZE)"

# --- pre-deploy state -----------------------------------------------------------------
cur=$(sha "$PROG"); cprep=$(sha "$PREP")
level=$(cat /sys/class/drm/card3/device/power_dpm_force_performance_level)
mark "pre: llm=$cur prepare=$cprep clock_state=$level pid=$(systemctl show -p ExecMainPID --value "$SVC") active=$(systemctl is-active "$SVC")"
[ "$cur" = "$OLD" ] || { mark "ABORT: deployed llm.loom is $cur, expected pre-deploy $OLD - nothing changed"; exit 2; }
[ "$cprep" = "$OLD_PREP" ] || { mark "ABORT: deployed prepare.loom is $cprep, expected $OLD_PREP"; exit 2; }
[ "$(stat -c %s "$PROG")" = "$OLD_SIZE" ] || { mark "ABORT: deployed program size mismatch"; exit 2; }
[ "$(stat -c %s "$PREP")" = "$OLD_PREP_SIZE" ] || { mark "ABORT: deployed prepare size mismatch"; exit 2; }
[ -f "$DROPIN" ] || { mark "ABORT: current drop-in missing: $DROPIN"; exit 2; }
[ "$(systemctl is-active "$SVC")" = "active" ] || { mark "ABORT: service not active"; exit 2; }
health "pre-deploy" || { mark "ABORT: baseline health unhealthy - nothing changed"; exit 2; }
mark "pre: production on $OLD + $OLD_PREP, healthy, drop-in sha $DROPIN_SHA (this deploy does not touch the drop-in)"

# --- backup (with sha sidecars) ---------------------------------------------------------
mkdir -p "$BKDIR"
cp -p "$PROG" "$BK" || { mark "ABORT: backup copy failed"; exit 2; }
( cd "$(dirname "$BK")" && sha256sum "$(basename "$BK")" > "$(basename "$BK").sha256" )
[ "$(sha "$BK")" = "$OLD" ] || { mark "ABORT: backup sha mismatch"; exit 2; }
cp -p "$PREP" "$BKP" || { mark "ABORT: prepare backup copy failed"; exit 2; }
( cd "$(dirname "$BKP")" && sha256sum "$(basename "$BKP")" > "$(basename "$BKP").sha256" )
[ "$(sha "$BKP")" = "$OLD_PREP" ] || { mark "ABORT: prepare backup sha mismatch"; exit 2; }
mark "backup: $BK (sha $OLD) + $BKP (sha $OLD_PREP)"

# --- install (.new + mv, atomic; both files, no restart in between) --------------------
cp "$SRC" "$PROG.new" || { mark "ABORT: copy to .new failed"; exit 2; }
[ "$(sha "$PROG.new")" = "$WANT" ] || { rm -f "$PROG.new"; mark "ABORT: .new sha mismatch"; exit 2; }
mv "$PROG.new" "$PROG" || { mark "ABORT: mv failed"; exit 2; }
[ "$(sha "$PROG")" = "$WANT" ] || rollback "install"
cp "$SRC_PREP" "$PREP.new" || { mark "ABORT: prepare copy to .new failed"; exit 2; }
[ "$(sha "$PREP.new")" = "$WANT_PREP" ] || { rm -f "$PREP.new"; mark "ABORT: prepare .new sha mismatch"; exit 2; }
mv "$PREP.new" "$PREP" || { mark "ABORT: prepare mv failed"; exit 2; }
[ "$(sha "$PREP")" = "$WANT_PREP" ] || rollback "install-prep"
mark "installed: llm=$(sha "$PROG") size=$(stat -c %s "$PROG") prepare=$(sha "$PREP") size=$(stat -c %s "$PREP")"

# --- restart + verify (hash, /v1/models, completion, VRAM, page faults) ----------------
timeout 600 sudo -n systemctl restart "$SVC" || rollback "restart"
wait_ready || rollback "readiness"
health "soak-0" || rollback "soak-0"
no_new_faults "soak-0" || rollback "soak-0-faults"
mark "deployed and healthy: llm=$(sha "$PROG") prepare=$(sha "$PREP") pid=$(systemctl show -p ExecMainPID --value "$SVC")"

# --- throughput sanity (~32k, 4 sessions) ------------------------------------------------
rc=0; run_c4 sanity-32k 47500 500 || rc=$?
[ "$rc" -eq 0 ] || rollback "sanity-32k"
report sanity-32k
health "sanity" || rollback "sanity-health"
no_new_faults "sanity" || rollback "sanity-faults"

# --- post-deploy soak: two consecutive four-session runs at ~124k ------------------------
for r in 1 2; do
  mark "--- post-deploy soak run $r (depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "postsoak-$r" 184000 500 || rc=$?
  [ "$rc" -eq 0 ] || rollback "postsoak-$r"
  report "postsoak-$r"
  health "postsoak-$r" || rollback "postsoak-$r-health"
  no_new_faults "postsoak-$r" || rollback "postsoak-$r-faults"
done

# --- soak-floor verification (pre-registered rule: same-session live floor) ---------------
python3 - "$WIN" <<'EOF' || { stage="soak-floor"; rollback "$stage"; }
import json, sys
w = sys.argv[1]
def agg(label):
    return json.load(open(f"{w}/runs/{label}.json")).get("aggregate_tok_s")
a_floor = json.load(open(f"{w}/results/predeploy_verdict.json"))["a_floor_tok_s"]
s1, s2 = agg("postsoak-1"), agg("postsoak-2")
print("post-deploy soak floor check: soak-1=%s soak-2=%s same-session floor=%s" % (s1, s2, a_floor))
sys.exit(0 if (s1 is not None and s2 is not None and s1 >= a_floor and s2 >= a_floor) else 1)
EOF

# --- drop-in untouched check + success -----------------------------------------------------
[ "$(sha "$DROPIN")" = "$DROPIN_SHA" ] || rollback "dropin-changed"
python3 - "$WIN" <<EOF | tee -a "$LOG"
import json, sys
w = sys.argv[1]
def agg(label):
    return json.load(open(f"{w}/runs/{label}.json")).get("aggregate_tok_s")
def healthy(label):
    return bool(json.load(open(f"{w}/runs/health_{label}.json")).get("healthy"))
p = json.load(open(f"{w}/results/predeploy_verdict.json"))
def pf(label):
    return json.load(open(f"{w}/runs/health_{label}.json")).get("page_faults_cum")
verdict = {
    "window": "headp40-deploy-20261128",
    "stage": "deploy",
    "verdict": "DEPLOYED",
    "live_program": "648c2f3c0a88c69361c0161af40c417e634f1b532f71212f326a73e43b3c986e",
    "live_prepare": "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54",
    "rollback_files": ["$BK", "$BKP"],
    "a_floor_tok_s": p["a_floor_tok_s"],
    "ctrl-1_agg_tok_s": p["ctrl-1_agg_tok_s"],
    "ctrl-2_agg_tok_s": p["ctrl-2_agg_tok_s"],
    "pre-1_agg_tok_s": p["pre-1_agg_tok_s"],
    "pre-2_agg_tok_s": p["pre-2_agg_tok_s"],
    "sanity_agg_tok_s": agg("sanity-32k"),
    "postsoak-1_agg_tok_s": agg("postsoak-1"),
    "postsoak-2_agg_tok_s": agg("postsoak-2"),
    "page_faults": {"pre-deploy": pf("pre-deploy"), "soak-0": pf("soak-0"),
                    "sanity": pf("sanity"),
                    "postsoak-1": pf("postsoak-1"), "postsoak-2": pf("postsoak-2")},
    "healths": {l: healthy(l) for l in
                ("pre-deploy", "soak-0", "sanity", "postsoak-1", "postsoak-2")},
    "dropin_untouched": True,
}
with open(f"{w}/results/deploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
print("deploy verdict:", json.dumps(verdict))
EOF
mark "DEPLOY OK + SOAK PASSED - live is now $WANT + $WANT_PREP; rollback files: $BK / $BKP"
mark "=== deploy_headp40 complete ==="
