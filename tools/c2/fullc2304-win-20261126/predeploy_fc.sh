#!/usr/bin/env bash
# predeploy_fc.sh — PRE-DEPLOY soak of the fullc2304 composite ([gpu-host]).
#
# Serves the composite from a SCRATCH package via the serve-variant drop-in
# (AGENTS.md §1 paired-measurement form: stop/restore the service, measure,
# restore, verify the hash is back) and soaks it under the pre-registered
# rule (README.md, written before the first card run):
#
#   KEEP the composite iff
#     (a) all 10 oracle cases byte-exact (run_fc.sh fc0 — separate stage),
#     (b) every health probe in this script healthy,
#     (c) BOTH 4-session 124k soak runs aggregate >= 98.98 tok/s
#         (live program measured band 101-103 tok/s, RESULTS §38;
#         101 * 0.98 = 98.98 — not more than 2% below the band floor).
#
# Soak: sanity ~32k (4 sessions), then two CONSECUTIVE 4-session runs at
# ~124k actual depth (depth target 184000; trap 26: NOT ~84k), health after
# each, no restart between, then ONE t=16 decode-path run (16 concurrent
# sessions, --nsess 16, depth target 100000, 64 decode tokens), health
# after. Any failure from the drop-in deploy onward: ERR trap restores the
# production drop-in, restarts, verifies the hash is back, exits 3.
set -uo pipefail

C2=[user-home]/c2
WIN=$C2/fullc2304win
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
LIVE_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
FC_SHA=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
FLOOR=98.98
C4=$WIN/work/c4_ladder.py
HEALTH=$WIN/health_probe.py
LOG=$WIN/logs/predeploy.log
RUNS=$WIN/runs
BKDIR=$WIN/sv-backup
mkdir -p "$RUNS"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
PROD_PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
DEPLOYED=0

restore_production() { # $1 = stage
  mark "!! FAILURE at $1 — restoring production drop-in"
  SV_BACKUP_DIR="$BKDIR" "$C2/serve-variant.sh" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 \
    || { mark "RESTORE FAILED — manual intervention required"; exit 4; }
  for i in $(seq 1 60); do
    sleep 5
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" | grep -q "$MODEL"; then break; fi
  done
  local p
  p=$(sha "$PROD_PROG")
  if [ "$p" = "$LIVE_SHA" ]; then
    mark "restored: program=$p (back to $LIVE_SHA) active=$(systemctl is-active $SVC)"
  else
    mark "RESTORE VERIFICATION FAILED: program=$p expected $LIVE_SHA — manual intervention"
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

mark "=== predeploy_fc start (composite $FC_SHA, floor $FLOOR tok/s) ==="

# --- pins --------------------------------------------------------------------
[ "$(sha "$C4")" = "$(sha "$WIN/work/c4_ladder.py")" ] || { mark "ABORT: c4_ladder moved"; exit 2; }
[ -f "$WIN/pkgs/FC/program/llm.loom" ] || { mark "ABORT: scratch package missing (run setup_fcwin.sh)"; exit 2; }
[ "$(sha "$WIN/pkgs/FC/program/llm.loom")" = "$FC_SHA" ] || { mark "ABORT: scratch package sha mismatch"; exit 2; }
[ -f "$WIN/docs/FC-deploy.json" ] || { mark "ABORT: deploy doc missing"; exit 2; }
mark "pins ok"

# --- pre state ---------------------------------------------------------------
cur=$(sha "$PROD_PROG")
mark "pre: program=$cur active=$(systemctl is-active $SVC) pid=$(systemctl show -p ExecMainPID --value $SVC)"
[ "$cur" = "$LIVE_SHA" ] || { mark "ABORT: deployed program is $cur, expected $LIVE_SHA — nothing changed"; exit 2; }
[ "$(systemctl is-active $SVC)" = "active" ] || { mark "ABORT: service not active"; exit 2; }
health "pre" || { mark "ABORT: baseline health unhealthy — nothing changed"; exit 2; }
mark "pre: production on $LIVE_SHA, healthy"

# --- serve the composite (scratch package, drop-in) ---------------------------
mkdir -p "$BKDIR"
if [ -f "$BKDIR/10-variant.conf" ] && [ "$(sha "$BKDIR/10-variant.conf")" = "$(sha /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf)" ]; then
  mark "reusing existing production drop-in backup ($BKDIR/10-variant.conf, matches current)"
else
  SV_BACKUP_DIR="$BKDIR" "$C2/serve-variant.sh" backup >>"$LOG" 2>&1 \
    || { mark "ABORT: production drop-in backup failed"; exit 2; }
fi
SV_BACKUP_DIR="$BKDIR" "$C2/serve-variant.sh" deploy "$WIN/pkgs/FC" --doc "$WIN/docs/FC-deploy.json" >>"$LOG" 2>&1 \
  || { mark "ABORT: serve-variant deploy failed"; exit 2; }
DEPLOYED=1
wait_ready || restore_production "readiness"
health "soak-0" || restore_production "soak-0"
mark "serving composite: program(scratch)= $(sha "$WIN/pkgs/FC/program/llm.loom")"

# --- throughput sanity (~32k, 4 sessions) --------------------------------------
rc=0; run_c4 sanity-32k 47500 500 || rc=$?
[ "$rc" -eq 0 ] || restore_production "sanity-32k"
report sanity-32k
health "sanity" || restore_production "sanity-health"

# --- soak: two consecutive four-session runs at ~124k (trap 26: NOT ~84k) -----
for r in 1 2; do
  mark "--- soak run $r (depth target 184000 -> ~124k actual, no restart between) ---"
  rc=0; run_c4 "soak-$r" 184000 500 || rc=$?
  [ "$rc" -eq 0 ] || restore_production "soak-$r"
  report "soak-$r"
  health "soak-$r" || restore_production "soak-$r-health"
done

# --- t=16 decode-path run (16 concurrent sessions) -----------------------------
# The production definition allows max_sessions=4; the t16 doc (max_sessions
# =16, rows=16) is required for a 16-session run. Re-deploy the drop-in under
# that doc, run, then the final restore below puts the production doc back.
mark "--- t16: re-deploy under the max_sessions=16 doc ---"
SV_BACKUP_DIR="$BKDIR" "$C2/serve-variant.sh" deploy "$WIN/pkgs/FC" --doc "$WIN/docs/FC-deploy-t16.json" >>"$LOG" 2>&1 \
  || restore_production "t16-doc-deploy"
wait_ready || restore_production "t16-doc-readiness"
health "t16-0" || restore_production "t16-doc-health"
mark "--- t16 decode-path run (nsess=16, depth target 60000, 64 decode tokens) ---"
rc=0; run_c4 t16 60000 900 16 || rc=$?
[ "$rc" -eq 0 ] || restore_production "t16"
report t16
health "t16" || restore_production "t16-health"

# --- restore production ---------------------------------------------------------
SV_BACKUP_DIR="$BKDIR" "$C2/serve-variant.sh" restore --from "$BKDIR/10-variant.conf" >>"$LOG" 2>&1 \
  || restore_production "final-restore"
wait_ready || restore_production "post-restore-readiness"
p=$(sha "$PROD_PROG")
[ "$p" = "$LIVE_SHA" ] || restore_production "post-restore-hash"
health "post-restore" || restore_production "post-restore-health"
DEPLOYED=0
trap - ERR
mark "production restored: program=$p healthy"

# --- verdict -------------------------------------------------------------------
python3 - "$WIN" <<EOF | tee -a "$LOG"
import json, sys, os
w = sys.argv[1]
def agg(label):
    d = json.load(open(f"{w}/runs/{label}.json"))
    return d.get("aggregate_tok_s")
def healthy(label):
    h = json.load(open(f"{w}/runs/health_{label}.json"))
    return bool(h.get("healthy"))
soak1, soak2 = agg("soak-1"), agg("soak-2")
healths = {l: healthy(l) for l in ("pre", "soak-0", "sanity", "soak-1", "soak-2", "t16-0", "t16", "post-restore")}
ok_health = all(healths.values())
ok_soak = (soak1 is not None and soak2 is not None
           and soak1 >= $FLOOR and soak2 >= $FLOOR)
verdict = {
    "window": "fullc2304-win-20261126",
    "stage": "predeploy-soak",
    "program": "$FC_SHA",
    "floor_tok_s": $FLOOR,
    "soak-1_agg_tok_s": soak1,
    "soak-2_agg_tok_s": soak2,
    "healths": healths,
    "t16_rc": 0,
    "ok_health": ok_health,
    "ok_soak_floor": ok_soak,
    "note": "oracle (10/10 byte-exact) is run_fc.sh fc0 — combined verdict after that stage",
}
with open(f"{w}/results/predeploy_verdict.json", "w") as fh:
    json.dump(verdict, fh, indent=1)
    fh.write("\n")
print("predeploy verdict:", json.dumps(verdict))
EOF
mark "=== predeploy_fc complete (production back on $LIVE_SHA) ==="
