#!/usr/bin/env bash
# deploy_fc.sh — deploy the fullc2304 composite to the Inkling card and soak
# it. RUN ON [gpu-host], ONLY after:
#   (a) run_fc.sh fc0: all 10 oracle cases byte-exact, and
#   (b) predeploy_fc.sh: verdict ok_health && ok_soak_floor (README rule).
# AGENTS.md §1 deployment clause, verbatim in practice: backup the live
# program with a sha256 sidecar, install via .new + mv, restart, verify the
# program hash + /v1/models + a real completion + VRAM + page-fault counts,
# then soak AFTER deploy as well. Any verification failure or soak
# degradation -> automatic rollback to the backup, rollback verified by hash.
set -uo pipefail

C2=[user-home]/c2
WIN=$C2/fullc2304win
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PKG=[deploy-root]/Inkling-2-Mini-fp8kv
PROG=$PKG/program/llm.loom
WANT=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
WANT_SIZE=5844674
OLD=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
OLD_SIZE=5812454
FLOOR=98.98   # live program measured band 101-103 tok/s (RESULTS §38); 101*0.98
SRC=$WIN/programs/llm.fullc2304.loom
C4=$WIN/work/c4_ladder.py
HEALTH=$WIN/health_probe.py
BK=[user-home]/deploy/llm.loom.pre-fullc2304.$(date -u +%Y%m%dT%H%M%SZ)
DBKDIR=$WIN/sv-backup-deploy
DBK=$DBKDIR/10-variant.conf
DROPIN=/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf
LOG=$WIN/logs/deploy.log
RUNS=$WIN/runs
mkdir -p "$WIN/runs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

rollback() { # $1 = stage
  mark "!! DEGRADED at $1 — rolling back program AND drop-in"
  cp -p "$BK" "$PROG.rb" && mv "$PROG.rb" "$PROG"
  sudo -n cp "$DBK" "$DROPIN"
  sudo -n systemctl daemon-reload
  sudo -n systemctl restart "$SVC"
  wait_ready
  local p d
  p=$(sha "$PROG")
  d=$(sha "$DROPIN")
  if [ "$p" = "$OLD" ] && [ "$d" = "$(sha "$DBK")" ]; then
    health "post-rollback" || true
    mark "rolled back and VERIFIED: program=$p (=$OLD) drop-in=$d (=$ (sha "$DBK")) active=$(systemctl is-active $SVC) — rollback files: $BK / $DBK"
  else
    mark "ROLLBACK VERIFICATION FAILED: program=$p expected $OLD, drop-in=$d — manual intervention required"
    exit 5
  fi
  python3 - "$WIN" "$1" "$BK" <<'EOF' | tee -a "$LOG"
import json, sys
w, stage, bk = sys.argv[1:4]
verdict = {"window": "fullc2304-win-20261126", "stage": "deploy",
           "verdict": "ROLLED_BACK", "failed_at": stage,
           "live_program_after": "472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae",
           "rollback_file": bk}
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

health() { # $1 = label — returns 0 iff healthy
  python3 "$HEALTH" "$RUNS/health_$1.json" >>"$LOG" 2>&1
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$RUNS/health_$1.json"
}

run_c4() { # $1 = label  $2 = depth target  $3 = timeout  [nsess]
  local label=$1 depth=$2 to=$3 nsess=${4:-4} rc=0
  local out="$RUNS/$label.stdout"
  local nflag=()
  [ "$nsess" != "4" ] && nflag=(--nsess "$nsess")
  mark "RUN c4 $label (depth target $depth, nsess=$nsess, 64 decode tokens, temperature 1.0)"
  timeout "$to" python3 "$C4" "$label" "$depth" 64 "$RUNS/$label.json" \
    --temperature 1.0 "${nflag[@]}" > "$out" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ] && grep -q PREFIX_CACHE_REFUSED "$out"; then
    mark "RETRY c4 $label (PREFIX_CACHE_REFUSED — instrument defect, one fresh-salt retry)"
    timeout "$to" python3 "$C4" "$label" "$depth" 64 "$RUNS/$label.json" \
      --temperature 1.0 "${nflag[@]}" >> "$out" 2>&1 || rc=$?
  fi
  tail -5 "$out" | tee -a "$LOG"
  mark "RUN c4 $label done rc=$rc"
  return $rc
}

report() { # $1 = label — print the c4 run's numbers
  python3 - "$RUNS/$1.json" <<'EOF' | tee -a "$LOG"
import json, sys
d = json.load(open(sys.argv[1]))
rows = d.get("rows") or []
print("  %s: prompt_tokens=%s agg_tok_s=%s wall_s=%s cached_all_zero=%s" % (
    d.get("label"), [x.get("prompt_tokens") for x in rows],
    d.get("aggregate_tok_s"), d.get("wall_s"), d.get("cached_tokens_all_zero")))
EOF
}

mark "=== deploy_fc start (WIN-authorized: fullc2304 composite $WANT) ==="

# --- gate check: both preconditions must be recorded ---------------------------
python3 - "$WIN" <<'EOF' || { mark "ABORT: preconditions not met (need run_fc.sh fc0 10/10 byte-exact AND predeploy_fc verdict ok)"; exit 2; }
import json, sys
w = sys.argv[1]
v = json.load(open(f"{w}/results/predeploy_verdict.json"))
if not (v.get("ok_health") and v.get("ok_soak_floor")):
    print("predeploy verdict not ok:", v, file=sys.stderr)
    sys.exit(1)
# fc0 oracle: results/fc0/summary.json — non-diagnostic mode raised on any
# non-passed case, so rc=0 already means all byte-exact; verify the record.
s = json.load(open(f"{w}/results/fc0/summary.json"))
want = ["ffa_base_fresh", "ffa_base_pop", "ffa_fuse_fresh", "ffa_fuse_pop",
        "ffb_base_t4p", "ffb_base_t16p", "ffb_base_t16f",
        "ffb_fuse_t4p", "ffb_fuse_t16p", "ffb_fuse_t16f"]
cases = s.get("cases", {})
for c in want:
    e = cases.get(c)
    if e is None or e.get("correctness") != "passed":
        print(f"oracle case missing or not passed: {c}: {e}", file=sys.stderr)
        sys.exit(1)
print("gates: predeploy verdict ok; oracle 10/10 cases recorded passed")
EOF

# --- pins ----------------------------------------------------------------------
[ "$(sha "$SRC")" = "$WANT" ] || { mark "ABORT: deploy source sha $(sha "$SRC") != $WANT"; exit 2; }
[ "$(stat -c %s "$SRC")" = "$WANT_SIZE" ] || { mark "ABORT: deploy source size mismatch"; exit 2; }
mark "pins ok (source $WANT, $WANT_SIZE B)"

# --- pre-deploy state -----------------------------------------------------------
cur=$(sha "$PROG"); cursize=$(stat -c %s "$PROG")
mark "pre: program=$cur size=$cursize pid=$(systemctl show -p ExecMainPID --value "$SVC") active=$(systemctl is-active "$SVC")"
[ "$cur" = "$OLD" ] || { mark "ABORT: deployed program is $cur, expected pre-deploy $OLD — nothing changed"; exit 2; }
[ "$cursize" = "$OLD_SIZE" ] || { mark "ABORT: deployed program size $cursize != $OLD_SIZE"; exit 2; }
[ "$(systemctl is-active "$SVC")" = "active" ] || { mark "ABORT: service not active"; exit 2; }
health "pre-deploy" || { mark "ABORT: baseline health unhealthy — nothing changed"; exit 2; }
mark "pre: production on $OLD, healthy"

# --- backup (with sha sidecars) -------------------------------------------------
[ -f "$DROPIN" ] || { mark "ABORT: current drop-in missing: $DROPIN"; exit 2; }
mkdir -p "$DBKDIR"
cp -p "$PROG" "$BK" || { mark "ABORT: backup copy failed"; exit 2; }
( cd "$(dirname "$BK")" && sha256sum "$(basename "$BK")" > "$(basename "$BK").sha256" )
[ "$(sha "$BK")" = "$OLD" ] || { mark "ABORT: backup sha mismatch"; exit 2; }
cp -p "$DROPIN" "$DBK" || { mark "ABORT: drop-in backup failed"; exit 2; }
( cd "$DBKDIR" && sha256sum "10-variant.conf" > "10-variant.conf.sha256" )
mark "backup: $BK (sha $OLD) + $DBK (drop-in)"

# --- install (.new + mv, atomic) --------------------------------------------------
cp "$SRC" "$PROG.new" || { mark "ABORT: copy to .new failed"; exit 2; }
[ "$(sha "$PROG.new")" = "$WANT" ] || { rm -f "$PROG.new"; mark "ABORT: .new sha mismatch"; exit 2; }
mv "$PROG.new" "$PROG" || { mark "ABORT: mv failed"; exit 2; }
[ "$(sha "$PROG")" = "$WANT" ] || rollback "install"
mark "installed: program=$(sha "$PROG") size=$(stat -c %s "$PROG")"

sudo -n systemctl restart "$SVC" || rollback "restart"
wait_ready || rollback "readiness"
health "soak-0" || rollback "soak-0"
mark "deployed and healthy: program=$(sha "$PROG")"

# --- throughput sanity (~32k) ----------------------------------------------------
rc=0; run_c4 sanity-32k 47500 500 || rc=$?
[ "$rc" -eq 0 ] || rollback "sanity-32k"
report sanity-32k
health "sanity" || rollback "sanity-health"

# --- post-deploy soak: two consecutive four-session runs at ~124k ----------------
for r in 1 2; do
  mark "--- post-deploy soak run $r (depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "postsoak-$r" 184000 500 || rc=$?
  [ "$rc" -eq 0 ] || rollback "postsoak-$r"
  report "postsoak-$r"
  health "postsoak-$r" || rollback "postsoak-$r-health"
done

# --- post-deploy t=16 decode-path run --------------------------------------------
# The production definition allows max_sessions=4; swap the drop-in to the
# max_sessions=16 t16 doc (production package), run, then restore the saved
# production drop-in.
mark "--- post-t16: re-deploy under the max_sessions=16 doc (production package) ---"
SV_BACKUP_DIR="$DBKDIR" "$C2/serve-variant.sh" deploy "$PKG" --doc "$WIN/docs/FC-t16-prod.json" >>"$LOG" 2>&1 \
  || rollback "t16-doc-deploy"
health "post-t16-0" || rollback "post-t16-doc-health"
mark "--- post-deploy t16 decode-path run (nsess=16, depth target 60000) ---"
rc=0; run_c4 post-t16 60000 900 16 || rc=$?
[ "$rc" -eq 0 ] || rollback "post-t16"
report post-t16
health "post-t16" || rollback "post-t16-health"
SV_BACKUP_DIR="$DBKDIR" "$C2/serve-variant.sh" restore --from "$DBK" >>"$LOG" 2>&1 \
  || rollback "post-t16-restore"
wait_ready || rollback "post-t16-restore-readiness"
p=$(sha "$PROG")
[ "$p" = "$WANT" ] || rollback "post-t16-restore-hash"
[ "$(sha "$DROPIN")" = "$(sha "$DBK")" ] || rollback "post-t16-restore-dropin"
mark "production drop-in restored after t16; program still $p"

# --- soak-floor verification (pre-registered rule) ---------------------------------
python3 - "$WIN" "$FLOOR" <<'EOF' || { stage="soak-floor"; rollback "$stage"; }
import json, sys
w, floor = sys.argv[1], float(sys.argv[2])
def agg(label):
    return json.load(open(f"{w}/runs/{label}.json")).get("aggregate_tok_s")
s1, s2 = agg("postsoak-1"), agg("postsoak-2")
print("post-deploy soak floor check: soak-1=%s soak-2=%s floor=%s" % (s1, s2, floor))
sys.exit(0 if (s1 is not None and s2 is not None and s1 >= floor and s2 >= floor) else 1)
EOF

# --- success ------------------------------------------------------------------------
python3 - "$WIN" <<'EOF' | tee -a "$LOG"
import json, sys
w = sys.argv[1]
def agg(label):
    return json.load(open(f"{w}/runs/{label}.json")).get("aggregate_tok_s")
def healthy(label):
    return bool(json.load(open(f"{w}/runs/health_{label}.json")).get("healthy"))
verdict = {
    "window": "fullc2304-win-20261126",
    "stage": "deploy",
    "verdict": "DEPLOYED",
    "live_program": "9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb",
    "rollback_file": None,
    "sanity_agg_tok_s": agg("sanity-32k"),
    "postsoak-1_agg_tok_s": agg("postsoak-1"),
    "postsoak-2_agg_tok_s": agg("postsoak-2"),
    "t16_rc": 0,
    "healths": {l: healthy(l) for l in
                ("pre-deploy", "soak-0", "sanity", "postsoak-1",
                 "postsoak-2", "post-t16-0", "post-t16")},
    "dropin_restored": True,
    "rollback_files": [None, None],
}
with open(f"{w}/results/deploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1); fh.write("\n")
print("deploy verdict:", json.dumps(verdict))
EOF
mark "DEPLOY OK + SOAK PASSED — live program is now $WANT; rollback file: $BK (sha $OLD)"
mark "=== deploy_fc complete ==="
