#!/usr/bin/env bash
# run_pairwin3.sh — end-to-end A/B pair window 3 driver. Runs AS [user] ON
# [gpu-host]. Redesign of pairwin-20261126 (window 2, UNRESOLVED on the null gate):
# 8 real pairs (A_i B_i) + 8 structural null pairs (N_ja N_jb = two
# consecutive runs of the SAME arm, A, same workload), interleaved in a fixed
# order. The nulls now have the same structure as the real pairs (first of two
# adjacent runs over second, one service transition between), so within-session
# drift sits in both distributions and the rank test compares like with like.
#
# Arms (hash-pinned; see README.md):
#   A deployed 3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2
#   B bundle   8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478
#              (scratch package $B/pkgs/B, deploy doc $B/docs/B-deploy.json)
#
# Order (fixed, written before the window):
#   A1 B1 | N1a N1b | A2 B2 | N2a N2b | ... | A8 B8 | N8a N8b
# Every run starts from a freshly restarted, empty-pool service:
#   A1: drain + restart; B_i: serve-variant.sh deploy;
#   N_ia: serve-variant.sh restore --from $BACKUP; N_ib: restart (clean pool);
#   A_{i+1}: serve-variant.sh restore --from $BACKUP; final: restore.
#
# Workload: c4_ladder.py — 4 concurrent sessions, depth target 184000
# (actual ~124,43x prompt tokens recorded per run), 64 decode tokens,
# temperature 1.0, unique salt per run; non-zero cached_tokens is refused by
# the harness (exit 1 -> driver halt -> production restore first).
#
# Per-run provenance (runs/<label>.context.json): arm program sha, deploy doc
# sha, ExecMainPID, GPU state before/after, page-fault delta, salt, per-session
# decode_s, prompt shas.
#
# Hard cap: 180 min from driver start, 10 min stop buffer. After every
# completed block the driver projects completion (elapsed + remaining c4 runs x
# measured mean c4 wall + remaining transitions x 30 s + final restore); if the
# projection exceeds cap - buffer it stops after that block: final restore,
# halt, cap_stop.json (the analyzer flags the verdict UNDERPOWERED).
#
# Any failure (run refused, deploy refused, service not ready) halts the driver
# and restores production FIRST (an outage is not a trade).
set -Eeuo pipefail

B=[user-home]/c2/pairwin3-20261127
C2=[user-home]/c2
MODEL=inkling-fp8-4x192k
A_PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
A_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
B_PKG=$B/pkgs/B
B_PROG=$B_PKG/program/llm.loom
B_DOC=$B/docs/B-deploy.json
BACKUP=$B/backup/10-variant.conf
SVC=loom-serve-gfx12
PORT=8402
DEPTH=184000
NTOK=64
HARD_CAP_S=$((180 * 60))
STOP_BUFFER_S=$((10 * 60))
export SV_DROPIN_DIR=/etc/systemd/system/loom-serve-gfx12.service.d

LOG=$B/driver.log
mkdir -p "$B/runs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }

wait_ready() {
  local i code
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -m 5 "http://127.0.0.1:$PORT/v1/models" || true)
    if [ "$code" = "200" ]; then mark "ready after $((i * 10))s"; return 0; fi
    sleep 10
  done
  mark "FAIL: service not ready after 900s"
  return 1
}

gpu_state() {
  local mclk temp vram faults pid
  mclk=$(rocm-smi -d 1 --showclocks 2>/dev/null | grep -m1 -oE 'mclk clock level: [0-9]+: \([0-9]+Mhz\)' || echo "?")
  temp=$(rocm-smi -d 1 --showtemp 2>/dev/null | grep -m1 -oE 'junction\) \(C\): [0-9]+' || echo "?")
  vram=$(rocm-smi -d 1 --showmeminfo vram 2>/dev/null | grep -m1 -oE 'Used Memory \(B\): [0-9]+' || echo "?")
  faults=$(sudo -n dmesg 2>/dev/null | grep -c '0000:64:00.0.*page fault' || true)
  pid=$(systemctl show "$SVC" -p ExecMainPID --value)
  python3 -c 'import json,sys
print(json.dumps({"mclk": sys.argv[1], "temp_junction_C": sys.argv[2], "vram_used_b": sys.argv[3], "gpu_page_faults_cum": int(sys.argv[4] or 0), "ExecMainPID": int(sys.argv[5])}))' \
    "$mclk" "$temp" "$vram" "$faults" "$pid"
}

restore_prod() {
  mark "RESTORE production (window backup $BACKUP)"
  bash "$C2/serve-variant.sh" restore --from "$BACKUP" 2>&1 | tee -a "$LOG"
  mark "RESTORE done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

restart_prod() {
  mark "RESTART production (clean pool)"
  sudo -n systemctl restart "$SVC"
  wait_ready
  mark "RESTART done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

deploy_arm_b() {
  mark "DEPLOY arm B"
  bash "$C2/serve-variant.sh" deploy "$B_PKG" --doc "$B_DOC" 2>&1 | tee -a "$LOG"
  mark "DEPLOY B done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

run_c4() { # <label> <arm> <arm_prog> <doc>
  local label=$1 arm=$2 arm_prog=$3 doc=$4 rc=0
  mark "RUN c4 $label start (arm $arm)"
  local pre post t0 t1
  pre=$(gpu_state); t0=$(date +%s)
  python3 "$C2/c4_ladder.py" "$label" "$DEPTH" "$NTOK" "$B/runs/$label.json" > "$B/runs/$label.stdout" 2>&1 || rc=$?
  t1=$(date +%s); post=$(gpu_state)
  python3 - "$label" "$arm" "$arm_prog" "$doc" "$pre" "$post" "$rc" "$t0" "$t1" "$B/runs/$label.json" > "$B/runs/$label.context.json" <<'EOF'
import hashlib, importlib.util, json, sys
label, arm, arm_prog, doc, pre, post, rc, t0, t1, summary = sys.argv[1:11]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

ctx = {
    "label": label, "arm": arm,
    "arm_program_path": arm_prog, "arm_program_sha": sha(arm_prog),
    "deploy_doc_path": doc, "deploy_doc_sha": sha(doc),
    "t0_epoch": int(t0), "t1_epoch": int(t1), "rc": int(rc),
    "gpu_before": json.loads(pre), "gpu_after": json.loads(post),
    "page_fault_delta": int(json.loads(post)["gpu_page_faults_cum"])
                        - int(json.loads(pre)["gpu_page_faults_cum"]),
    "summary": summary,
}
try:
    s = json.load(open(summary))
    spec = importlib.util.spec_from_file_location(
        "c4l", "[user-home]/c2/c4_ladder.py")
    c4l = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c4l)
    ctx["salt"] = s["salt"]
    ctx["aggregate_tok_s"] = s["aggregate_tok_s"]
    ctx["wall_s"] = s["wall_s"]
    ctx["prompt_shas"] = {
        "s%d" % k: hashlib.sha256(
            c4l.make_prompt(k, s["depth_target"], s["salt"]).encode()
        ).hexdigest()
        for k in range(4)}
    ctx["prompt_tokens"] = [r.get("prompt_tokens") for r in s["rows"]]
    ctx["cached_tokens"] = [r.get("cached_tokens") for r in s["rows"]]
    ctx["tok_s_per_session"] = [r.get("tok_s") for r in s["rows"]]
    ctx["ttft_s_per_session"] = [r.get("ttft") for r in s["rows"]]
    ctx["decode_s_per_session"] = [r.get("decode_s") for r in s["rows"]]
    ctx["tokens_per_session"] = [r.get("tokens") for r in s["rows"]]
    ctx["text_per_session"] = [r.get("text") for r in s["rows"]]
except Exception as e:
    ctx["context_error"] = "%s: %s" % (type(e).__name__, e)
print(json.dumps(ctx, indent=1))
EOF
  mark "RUN c4 $label done rc=$rc"
  return "$rc"
}

final_restore() {
  mark "FINAL RESTORE production (window backup $BACKUP)"
  bash "$C2/serve-variant.sh" restore --from "$BACKUP" 2>&1 | tee -a "$LOG"
  mark "FINAL RESTORE done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

# Cap guard: project completion after the just-finished block. Prints the
# projection; exits 1 when the window must stop (caller does final restore).
check_cap() { # <blocks_done>
  local blocks_done=$1 proj
  proj=$(python3 - "$B" "$blocks_done" "$HARD_CAP_S" "$STOP_BUFFER_S" "$LOG" <<'EOF'
import glob, json, os, sys
from datetime import datetime, timezone
b, done, cap, buf, log = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
walls = []
for f in glob.glob(os.path.join(b, "runs", "*.json")):
    if ".context." in os.path.basename(f):
        continue
    try:
        walls.append(float(json.load(open(f))["wall_s"]))
    except Exception:
        pass
start = None
for line in open(log):
    if "driver start" in line:
        parts = line.split()
        start = datetime.strptime(parts[1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        break
if start is None:
    print(cap)
    sys.exit(0)
elapsed = (datetime.now(timezone.utc) - start).total_seconds()
avg_wall = sum(walls) / len(walls) if walls else 205.0
runs_done = 4 * done
runs_left = 32 - runs_done
trans_left = runs_left + 1  # one transition per remaining run + final restore
projected = elapsed + runs_left * avg_wall + trans_left * 30.0
print("%.0f" % projected)
EOF
)
  echo "cap guard after block $blocks_done: projected ${proj}s (cap $HARD_CAP_S s, buffer $STOP_BUFFER_S s)" | tee -a "$LOG"
  if [ "$proj" -gt $((HARD_CAP_S - STOP_BUFFER_S)) ]; then
    mark "CAP GUARD: projected ${proj}s exceeds cap-buffer — stopping after block $blocks_done"
    echo "{\"stopped_after_block\": $blocks_done, \"projected_s\": $proj, \"hard_cap_s\": $HARD_CAP_S}" > "$B/cap_stop.json"
    return 1
  fi
  return 0
}

trap 'mark "DRIVER FAILED at line $LINENO: $BASH_COMMAND — restoring production FIRST"; { final_restore || mark "CRITICAL: restore failed — MANUAL INTERVENTION REQUIRED"; }; mark "DRIVER HALTED"' ERR

mark "=== driver start: $(ts) ==="
python3 - "$B" <<EOF
import json, sys
meta = {
  "window": "pairwin3-20261127",
  "design": "8 real pairs (A_i B_i) + 8 structural null pairs (N_ja N_jb, same arm A), interleaved: A1 B1 N1a N1b ... A8 B8 N8a N8b",
  "arm_A": "3037bff8d13c88a22bb882b91592175bb2f7818f0b3ed5f2efdeb0ff38cf66d2",
  "arm_B": "8d6a44e77e1c1f16fb4aebf8e1d78e9eec2a9aa2d1bce39fc3a0a0b6ff6b5478",
  "workload": "c4_ladder.py depth_target=$DEPTH (actual ~124,43x), 64 decode tokens, temperature 1.0, salt per run",
  "statistic": "rho = S_first/S_second on decode-only (S = mean per-stream decode_s); exact one-sided Mann-Whitney on rho_real vs rho_null",
  "hard_cap_s": $HARD_CAP_S,
  "stop_buffer_s": $STOP_BUFFER_S,
}
json.dump(meta, open(sys.argv[1] + "/window_meta.json", "w"), indent=1)
EOF

# P1: drain leftover sessions, restart under the production drop-in so A1
# starts from the same state as every other A run (fresh, empty pool).
curl -sf -X POST -H "Content-Type: application/json" -d "{\"model\":\"$MODEL\"}" \
  "http://127.0.0.1:$PORT/v1/models/drain" -o /dev/null \
  || mark "WARN: drain returned non-zero (continuing; the restart follows)"
restart_prod

k=1
while [ "$k" -le 8 ]; do
  # --- real pair: A_k then B_k ---
  if [ "$k" -gt 1 ]; then
    restore_prod     # previous block ended on N_(k-1)b (arm A)
  fi
  run_c4 "A$k" A "$A_PROG" "$A_DOC"
  deploy_arm_b
  run_c4 "B$k" B "$B_PROG" "$B_DOC"
  # --- null pair: N_ka then N_kb (two consecutive A runs, same workload) ---
  restore_prod       # B -> A
  run_c4 "N${k}a" A "$A_PROG" "$A_DOC"
  restart_prod       # clean pool for the second null run (same as window 2 post-null)
  run_c4 "N${k}b" A "$A_PROG" "$A_DOC"
  if ! check_cap "$k"; then
    final_restore
    mark "=== driver complete (CAP GUARD): production restored; window underpowered at $k blocks ==="
    exit 0
  fi
  k=$((k + 1))
done

final_restore
mark "=== driver complete: production restored, window done ==="
