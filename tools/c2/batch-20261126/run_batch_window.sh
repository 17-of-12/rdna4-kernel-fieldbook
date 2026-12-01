#!/usr/bin/env bash
# run_batch_window.sh — end-to-end batch window driver. Runs AS [user] ON [gpu-host].
#
# Arms (hash-pinned, regenerated 2026-11-26 UTC by tools/c2/reproduce_program.sh bundle):
#   A deployed 3037bff8d13c…  (production, [deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom)
#   B bundle      8d6a44e77e1c…  ($B/arms/llm.B.loom)
#   C bundle-nocmb 99eda7af900e… ($B/arms/llm.C.loom)
#   D t1-only     5d61eb3af2bc…  ($B/arms/llm.D.loom)
#
# W1 (c4_ladder.py: 4 concurrent sessions, 184,000 depth, 64 decode tokens,
# temperature 1.0 default): order A1 B1 C1 D1 / An1 An2 / B2 C2 D2 A2 / C3 D3 A3 B3
# W2 (throughput_ladder.py --repeats 1, very_deep rung used for the comparison;
# t==1 is the only workload D can affect): order A D A D A D
#
# Every arm transition goes through bin/serve-variant.sh (drop-in swap + restart +
# program-sha + completion verification). Arm A runs on the production service
# itself; each A slot is preceded by a full restart so every A run starts from a
# freshly restarted, empty-pool service (state-identical across the window).
#
# Any failure (run refused, deploy refused, service not ready) halts the driver
# and restores production FIRST (an outage is not a trade). The window is then
# assessed from the recorded stages.
set -Eeuo pipefail

B=[user-home]/c2/batch-20261126
C2=[user-home]/c2
MODEL=inkling-fp8-4x192k
A_PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
A_DOC=[deploy-root]/deploy-fp8-4x192k-big.json
SVC=loom-serve-gfx12
PORT=8402
export SV_DROPIN_DIR=/etc/systemd/system/loom-serve-gfx12.service.d

LOG=$B/driver.log
mkdir -p "$B/runs" "$B/ledger"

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
  mark "RESTORE production (saved drop-in)"
  bash "$C2/serve-variant.sh" restore 2>&1 | tee -a "$LOG"
  mark "RESTORE done"
}

restart_prod() {
  mark "RESTART production (clean pool)"
  sudo -n systemctl restart "$SVC"
  wait_ready
  mark "RESTART done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

deploy_arm() {
  local arm=$1
  mark "DEPLOY arm $arm"
  bash "$C2/serve-variant.sh" deploy "$B/pkgs/$arm" --doc "$B/docs/$arm-deploy.json" 2>&1 | tee -a "$LOG"
  mark "DEPLOY $arm done pid=$(systemctl show "$SVC" -p ExecMainPID --value)"
}

run_c4() { # <label> <arm> <arm_prog> <doc>
  local label=$1 arm=$2 arm_prog=$3 doc=$4 rc=0
  mark "RUN c4 $label start (arm $arm)"
  local pre post t0 t1
  pre=$(gpu_state); t0=$(date +%s)
  python3 "$C2/c4_ladder.py" "$label" 184000 64 "$B/runs/$label.json" > "$B/runs/$label.stdout" 2>&1 || rc=$?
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
    ctx["text_per_session"] = [r.get("text") for r in s["rows"]]
except Exception as e:
    ctx["context_error"] = "%s: %s" % (type(e).__name__, e)
print(json.dumps(ctx, indent=1))
EOF
  mark "RUN c4 $label done rc=$rc"
  return "$rc"
}

run_w2() { # <label> <arm> <arm_prog> <doc>
  local label=$1 arm=$2 arm_prog=$3 doc=$4 rc=0
  mark "RUN w2 $label start (arm $arm)"
  python3 "$C2/throughput_ladder.py" --base "http://127.0.0.1:$PORT/v1" \
    --out "$B/ledger/$label.jsonl" --repeats 1 \
    --arm-program "$arm_prog" --deploy-doc "$doc" \
    > "$B/ledger/$label.stdout" 2>&1 || rc=$?
  mark "RUN w2 $label done rc=$rc"
  return "$rc"
}

trap 'mark "DRIVER FAILED at line $LINENO: $BASH_COMMAND — restoring production FIRST"; { restore_prod || mark "CRITICAL: restore failed — MANUAL INTERVENTION REQUIRED"; }; mark "DRIVER HALTED"' ERR

mark "=== driver start: $(ts) ==="

# P1: drain the leftover sessions, restart under the production drop-in so
# A1 starts from the same state as every other A run (fresh, empty pool).
curl -sf -X POST -H "Content-Type: application/json" -d "{\"model\":\"$MODEL\"}" \
  "http://127.0.0.1:$PORT/v1/models/drain" -o /dev/null \
  || mark "WARN: drain returned non-zero (continuing; the restart follows)"
restart_prod

# ------------------------------- W1 -----------------------------------------
run_c4 A1  A "$A_PROG" "$A_DOC"
deploy_arm B
run_c4 B1  B "$B/arms/llm.B.loom" "$B/docs/B-deploy.json"
deploy_arm C
run_c4 C1  C "$B/arms/llm.C.loom" "$B/docs/C-deploy.json"
deploy_arm D
run_c4 D1  D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"

restore_prod
run_c4 An1 A "$A_PROG" "$A_DOC"
restart_prod
run_c4 An2 A "$A_PROG" "$A_DOC"

deploy_arm B
run_c4 B2  B "$B/arms/llm.B.loom" "$B/docs/B-deploy.json"
deploy_arm C
run_c4 C2  C "$B/arms/llm.C.loom" "$B/docs/C-deploy.json"
deploy_arm D
run_c4 D2  D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"

restore_prod
run_c4 A2  A "$A_PROG" "$A_DOC"

deploy_arm C
run_c4 C3  C "$B/arms/llm.C.loom" "$B/docs/C-deploy.json"
deploy_arm D
run_c4 D3  D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"

restore_prod
run_c4 A3  A "$A_PROG" "$A_DOC"

deploy_arm B
run_c4 B3  B "$B/arms/llm.B.loom" "$B/docs/B-deploy.json"

# ------------------------------- W2 -----------------------------------------
restore_prod
run_w2 w2a1 A "$A_PROG" "$A_DOC"
deploy_arm D
run_w2 w2d1 D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"
restore_prod
run_w2 w2a2 A "$A_PROG" "$A_DOC"
deploy_arm D
run_w2 w2d2 D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"
restore_prod
run_w2 w2a3 A "$A_PROG" "$A_DOC"
deploy_arm D
run_w2 w2d3 D "$B/arms/llm.D.loom" "$B/docs/D-deploy.json"

# ----------------------------- final restore --------------------------------
restore_prod
mark "=== driver complete: production restored, window done ==="
