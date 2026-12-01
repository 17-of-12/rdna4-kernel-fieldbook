#!/usr/bin/env bash
# run_window.sh — reproduce/localise driver for the 2026-11-26 bundle deploy
# degradation. Runs AS [user] ON [gpu-host]. Sequence is pre-registered in
# README.md (written before the first run): B first, then A, same 3-run
# no-restart sequence at depth ~84k each; follow-ups (B at 32k x3, B at 124k
# x1) only if B dies. Any failure halts the driver and restores production
# FIRST. Nothing under [deploy-root] is written; both arms are scratch packages
# run through the serve-variant.sh drop-in mechanism.
set -Eeuo pipefail

W=[user-home]/c2/deployfail-20261127
C2=[user-home]/c2
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
NTOK=64
D84=124000    # target -> ~84k actual (incident depth 83,849)
D32=47500     # target -> ~32k actual (hypothesis 2)
D124=184000   # target -> ~124,43x actual (window shape, hypothesis 3)
CAP_S=3900    # 65 min driver budget; the task cap is 90 min incl. restore+report
export SV_DROPIN_DIR=/etc/systemd/system/loom-serve-gfx12.service.d
BACKUP=$W/backup/10-variant.conf
LOG=$W/driver.log
T0=$(date +%s)
RESTORED=0
mkdir -p "$W/runs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }

gpu_state() {
  local mclk temp vram faults pid
  mclk=$(rocm-smi -d 1 --showclocks 2>/dev/null | grep -m1 -oE 'mclk clock level: [0-9]+: \([0-9]+Mhz\)' || echo "?")
  temp=$(rocm-smi -d 1 --showtemp 2>/dev/null | grep -m1 -oE 'junction\) \(C\): [0-9]+' || echo "?")
  vram=$(rocm-smi -d 1 --showmeminfo vram 2>/dev/null | grep -m1 -oE 'Used Memory \(B\): [0-9]+' || echo "?")
  faults=$(sudo -n dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault' || true)
  pid=$(systemctl show "$SVC" -p ExecMainPID --value)
  python3 -c 'import json, sys
print(json.dumps({"mclk": sys.argv[1], "temp_junction_C": sys.argv[2], "vram_used_b": sys.argv[3], "gpu_page_faults_cum": int(sys.argv[4] or 0), "ExecMainPID": int(sys.argv[5])}))' \
    "$mclk" "$temp" "$vram" "${faults:-0}" "$pid"
}

event() { # <phase> <arm> <kind> <outcome> <detail>
  python3 - "$W" "$1" "$2" "$3" "$4" "${5:-}" "$(ts)" <<'EOF'
import json, os, sys
w, phase, arm, kind, outcome, detail, ts = sys.argv[1:8]
p = w + "/runs/matrix.json"
m = {"events": []}
if os.path.exists(p):
    m = json.load(open(p))
m["events"].append({"ts": ts, "phase": phase, "arm": arm, "kind": kind,
                    "outcome": outcome, "detail": detail})
json.dump(m, open(p, "w"), indent=1)
EOF
}

final_restore() {
  [ "$RESTORED" = 1 ] && return 0
  RESTORED=1
  mark "FINAL RESTORE production (window backup $BACKUP)"
  bash "$C2/serve-variant.sh" restore --from "$BACKUP" 2>&1 | tee -a "$LOG"
  mark "FINAL RESTORE done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

trap 'mark "DRIVER FAILED at line $LINENO: $BASH_COMMAND — restoring production FIRST"; { final_restore || mark "CRITICAL: restore failed — MANUAL INTERVENTION REQUIRED"; }; mark "DRIVER HALTED"' ERR

# --- cap guard: project completion; exit 1 when the window must stop --------
check_cap() { # <runs_left>
  local runs_left=$1 proj
  proj=$(python3 - "$W" "$T0" "$CAP_S" "$runs_left" <<'EOF'
import glob, json, os, sys
from datetime import datetime
w, t0, cap, left = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
walls = []
for f in glob.glob(w + "/runs/*.json"):
    b = os.path.basename(f)
    if ".context." in b or b.startswith("health_") or b == "matrix.json":
        continue
    try:
        d = json.load(open(f))
        if isinstance(d, dict) and "wall_s" in d:
            walls.append(float(d["wall_s"]))
    except Exception:
        pass
avg = sum(walls) / len(walls) if walls else 200.0
elapsed = (datetime.now() - datetime.fromtimestamp(t0)).total_seconds()
# each remaining run carries its preceding transition (~60 s) + final restore (~300 s)
print("%.0f" % (elapsed + left * (avg + 60.0) + 300.0))
EOF
)
  echo "=== cap check: projected ${proj}s (budget ${CAP_S}s)" | tee -a "$LOG"
  if [ "$proj" -gt "$CAP_S" ]; then
    event capguard "" stopped "projected ${proj}s > budget ${CAP_S}s — stopping after current step"
    return 1
  fi
  return 0
}

# --- preflight (fail closed; nothing is modified before this passes) --------
preflight() {
  local pins
  pins=$(cat "$W/pins.json")
  python3 - "$W" "$pins" <<'EOF' || exit 1
import json, subprocess, sys
w, pins_s = sys.argv[1], sys.argv[2]
pins = json.loads(pins_s)

def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()

errs = []
def chk(name, got, want):
    if got != want:
        errs.append("%s: got %r, want %r" % (name, got, want))

chk("service active", sh("systemctl is-active loom-serve-gfx12"), "active")
chk("live drop-in sha",
    sha("/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"),
    pins["production_dropin_sha"])
chk("backup sha", sha(pins["backup"]["path"]), pins["backup"]["sha"])
for arm, key in (("A", "arm_A"), ("B", "arm_B")):
    p = pins[key]["package"] + "/program/llm.loom"
    chk("%s program sha" % arm, sha(p), pins[key]["program_sha"])
    import os
    chk("%s program bytes" % arm, os.path.getsize(p), pins[key]["bytes"])
    chk("%s deploy doc sha" % arm, sha(pins[key]["deploy_doc"]),
        pins[key]["deploy_doc_sha"])
chk("c4_ladder sha", sha("[user-home]/c2/c4_ladder.py"),
    pins["tools"]["c4_ladder_sha"])
chk("serve-variant sha", sha("[user-home]/c2/serve-variant.sh"),
    pins["tools"]["serve_variant_sha"])
try:
    mid = sh("curl -s -m 10 http://127.0.0.1:8402/v1/models | python3 -c "
             "'import json,sys; print(json.load(sys.stdin)[\"data\"][0][\"id\"])'")
    chk("model id", mid, "inkling-fp8-4x192k")
    cap = sh("timeout 8 curl -s --no-buffer --max-time 5 "
             "-H 'X-Loom-Model: inkling-fp8-4x192k' http://127.0.0.1:8402/logz/stream | "
             "grep -m1 '\"text_memory\"' | sed 's/^data: //' | python3 -c "
             "'import json,sys; print(json.load(sys.stdin)[\"pool\"][\"capacity_tokens\"])'")
    chk("capacity_tokens (logz pool)", int(cap),
        pins["service"]["capacity_tokens_at_setup"])
except Exception as e:
    errs.append("models/pool query failed: %s: %s" % (type(e).__name__, e))
if errs:
    for e in errs:
        sys.stderr.write("PREFLIGHT REFUSED: %s\n" % e)
    sys.exit(1)
print("preflight: all pins verified")
EOF
  local selftest_out
  selftest_out=$(bash "$C2/serve-variant.sh" selftest 2>&1) || true
  echo "$selftest_out" | tail -3 | tee -a "$LOG"
  if ! echo "$selftest_out" | tail -1 | grep -q "serve-variant.sh selftest: PASS"; then
    echo "PREFLIGHT REFUSED: serve-variant.sh selftest failed (see driver.log)" >&2
    return 1
  fi
  python3 "$W/health_probe.py" "$W/runs/health_preflight.json" | tee -a "$LOG"
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$W/runs/health_preflight.json" \
    || { echo "PREFLIGHT REFUSED: baseline health probe unhealthy" >&2; return 1; }
  mark "preflight PASS (baseline: $(python3 -c 'import json; d=json.load(open("'$W'/runs/health_preflight.json")); print("faults", d["page_faults_cum"], "vram", d["vram_used_b"], "pid", d["ExecMainPID"])'))"
  return 0
}

deploy_arm() { # <arm> <pkg> <doc>
  mark "DEPLOY arm $1 (drain first)"
  curl -sf -X POST -H "Content-Type: application/json" -d "{\"model\":\"$MODEL\"}" \
    "http://127.0.0.1:$PORT/v1/models/drain" -o /dev/null \
    || mark "WARN: drain returned non-zero (continuing; the restart follows)"
  if bash "$C2/serve-variant.sh" deploy "$2" --doc "$3" 2>&1 | tee -a "$LOG"; then
    mark "DEPLOY $1 done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
    event "$1-deploy" "$1" deploy ok ""
    return 0
  fi
  event "$1-deploy" "$1" deploy failed "see driver.log"
  return 1
}

run_c4() { # <label> <arm> <depth>  — returns c4's rc
  local label=$1 arm=$2 depth=$3 rc=0
  local arm_prog arm_doc
  case $arm in
    A) arm_prog=$W/pkgs/A/program/llm.loom; arm_doc=$W/docs/A-deploy.json ;;
    B) arm_prog=$W/pkgs/B/program/llm.loom; arm_doc=$W/docs/B-deploy.json ;;
    *) echo "bad arm: $arm" >&2; return 9 ;;
  esac
  mark "RUN c4 $label start (arm $arm, depth target $depth, $NTOK new tokens)"
  local pre post t0 t1
  pre=$(gpu_state); t0=$(date +%s)
  python3 "$C2/c4_ladder.py" "$label" "$depth" "$NTOK" "$W/runs/$label.json" \
    > "$W/runs/$label.stdout" 2>&1 || rc=$?
  t1=$(date +%s); post=$(gpu_state)
  local summary=$W/runs/$label.json
  [ -f "$summary" ] || summary="-"
  python3 "$W/mkcontext.py" "$label" "$arm" "$arm_prog" "$arm_doc" \
    "$pre" "$post" "$rc" "$t0" "$t1" "$summary" "$W/runs/$label.context.json" \
    | tee -a "$LOG" >/dev/null
  mark "RUN c4 $label done rc=$rc"
  return $rc
}

health() { # <label> — returns 0 iff healthy
  python3 "$W/health_probe.py" "$W/runs/health_$1.json" | tee -a "$LOG" >/dev/null
  python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["healthy"] else 1)' \
    "$W/runs/health_$1.json"
}

arm_seq() { # <arm> <phase-prefix> <depth> <nruns> — sets ARM_OUTCOME
  local arm=$1 pref=$2 depth=$3 nruns=$4
  local pkg doc
  case $arm in
    A) pkg=$W/pkgs/A; doc=$W/docs/A-deploy.json ;;
    B) pkg=$W/pkgs/B; doc=$W/docs/B-deploy.json ;;
  esac
  if ! deploy_arm "$arm" "$pkg" "$doc"; then
    ARM_OUTCOME="dead:deploy"
    return 0
  fi
  local i rc sess
  for i in $(seq 1 "$nruns"); do
    local label="${pref}r${i}"
    rc=0
    run_c4 "$label" "$arm" "$depth" || rc=$?
    if [ "$rc" -ne 0 ] && grep -q PREFIX_CACHE_REFUSED "$W/runs/$label.stdout" 2>/dev/null; then
      mark "RETRY $label (fresh salt; a refusal is an instrument defect, not a result)"
      rc=0
      run_c4 "$label" "$arm" "$depth" || rc=$?
    fi
    if [ "$rc" -ne 0 ]; then
      ARM_OUTCOME="dead:run${i}"
      event "$pref" "$arm" "run$i" failed "c4 rc=$rc (all-or-most sessions failed; see $label.stdout)"
      return 0
    fi
    sess=$(python3 -c 'import json, sys
s = json.load(open(sys.argv[1]))
rows = s.get("rows") or []
toks = [r.get("tokens") for r in rows]
print("sessions %d/4 tokens=%s prompt=%s agg=%.1f wall=%.0fs" % (
    sum(1 for t in toks if t), toks,
    [r.get("prompt_tokens") for r in rows], s.get("aggregate_tok_s") or 0,
    s.get("wall_s") or 0))' "$W/runs/$label.json" 2>/dev/null || echo "no summary")
    local kind="ok"
    python3 -c 'import json, sys; sys.exit(0 if not json.load(open(sys.argv[1]))["degraded"] else 1)' \
      "$W/runs/$label.context.json" 2>/dev/null || kind="degraded"
    event "$pref" "$arm" "run$i" "$kind" "$sess"
    if ! health "health_${pref}r${i}"; then
      ARM_OUTCOME="dead:health${i}"
      event "$pref" "$arm" "health$i" failed "unhealthy after run $i (see health_${pref}r${i}.json)"
      return 0
    fi
    event "$pref" "$arm" "health$i" ok ""
    if ! check_cap $(( nruns - i )); then
      ARM_OUTCOME="stopped:cap"
      return 0
    fi
  done
  ARM_OUTCOME="survived"
}

mark "=== driver start: $(ts) (T0 epoch $T0, budget ${CAP_S}s) ==="
preflight || { mark "PREFLIGHT FAILED — nothing was modified; halting without restore"; exit 1; }

python3 - "$W" <<EOF
import json, sys
json.dump({
  "window": "deployfail-20261127",
  "incident": "2026-11-26 bundle deploy: run1 (84k, 4 sessions) 3/4 returned, run2 all 503 + empty /v1/models + 'waiting for capacity'; rollback restored service in 5s",
  "arms": json.load(open(sys.argv[1] + "/pins.json")),
  "sequence": "B84(3) -> A84(3) -> [if B died: B32(3), B124(1)] else [if budget: B124(2 bonus)]",
  "depths": {"D84_target": 124000, "D32_target": 47500, "D124_target": 184000,
             "note": "filler tokenizes to ~0.676x target; actuals recorded per run"},
  "workload": "c4_ladder.py, 4 concurrent sessions, 64 decode tokens, temperature 1.0, salt per run",
  "budget_s": $CAP_S,
}, open(sys.argv[1] + "/window_meta.json", "w"), indent=1)
EOF

# --- arm B (the suspect) first ----------------------------------------------
ARM_OUTCOME=""
arm_seq B B84 "$D84" 3
B_OUTCOME=$ARM_OUTCOME
mark "B outcome: $B_OUTCOME"

# --- arm A (the counterfactual), identical sequence --------------------------
ARM_OUTCOME=""
arm_seq A A84 "$D84" 3
A_OUTCOME=$ARM_OUTCOME
mark "A outcome: $A_OUTCOME"

# --- follow-ups ---------------------------------------------------------------
B32_OUTCOME=""; B124_OUTCOME=""; B124X_OUTCOME=""
if [[ "$B_OUTCOME" == dead:* ]]; then
  mark "B died ($B_OUTCOME) — follow-up H2: B at D32, same 3-run sequence"
  ARM_OUTCOME=""
  arm_seq B B32 "$D32" 3
  B32_OUTCOME=$ARM_OUTCOME
  mark "B@32k outcome: $B32_OUTCOME"
  if ! check_cap 1; then :; else
    mark "follow-up H3: B at D124 (window shape), single run"
    ARM_OUTCOME=""
    arm_seq B B124 "$D124" 1
    B124_OUTCOME=$ARM_OUTCOME
    mark "B@124k-single outcome: $B124_OUTCOME"
  fi
else
  # B survived: the heaviest covered shape, consecutive, if budget allows
  if check_cap 2; then
    mark "B survived 3x84k — bonus: two consecutive B runs at D124 (heaviest shape)"
    ARM_OUTCOME=""
    arm_seq B B124x "$D124" 2
    B124X_OUTCOME=$ARM_OUTCOME
    mark "B@124k-x2 outcome: $B124X_OUTCOME"
  else
    mark "cap: no budget left for the D124 bonus"
  fi
fi

# --- verdict ------------------------------------------------------------------
B_DIED=no; [[ "$B_OUTCOME" == dead:* ]] && B_DIED=yes
A_DIED=no; [[ "$A_OUTCOME" == dead:* ]] && A_DIED=yes
python3 - "$W" "$B_OUTCOME" "$A_OUTCOME" "$B_DIED" "$A_DIED" \
  "$B32_OUTCOME" "$B124_OUTCOME" "$B124X_OUTCOME" <<'EOF'
import json, sys
w, b, a, bd, ad, b32, b124, b124x = sys.argv[1:9]
v = {
  "B_84k_x3": b, "A_84k_x3": a, "B_32k_x3": b32 or "not_run",
  "B_124k_single": b124 or "not_run", "B_124k_x2_bonus": b124x or "not_run",
  "underpowered": b in ("stopped:cap",) or a in ("stopped:cap",),
}
if bd == "yes" and ad == "no":
    v["verdict"] = ("bundle-specific — B died at %s, A survived the same sequence "
                    "(at N runs / depth D: see matrix + context files)" % b)
elif bd == "yes" and ad == "yes":
    v["verdict"] = "not bundle-specific — the consecutive-load pattern kills both arms"
elif bd == "no" and ad == "yes":
    v["verdict"] = "UNEXPECTED — A (deployed) died at %s while B (bundle) survived" % a
else:
    if b124x and b124x.startswith("dead"):
        v["verdict"] = ("reproduces at depth 124k (window shape) after consecutive runs: B %s "
                        "(B survived 3x84k and A survived 3x84k; see report)" % b124x)
    else:
        v["verdict"] = "not reproducible in the 90-minute window (see matrix for what was tried)"
json.dump(v, open(w + "/runs/verdict.json", "w"), indent=1)
print(json.dumps(v, indent=1))
EOF
mark "verdict written: $(python3 -c 'import json; print(json.load(open("'$W'/runs/verdict.json"))["verdict"])')"

final_restore
mark "=== driver complete: production restored, window done ==="
