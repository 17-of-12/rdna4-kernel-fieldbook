#!/usr/bin/env bash
# window-nq.sh - normquant card window ([gpu-host]): equivalence + service
# level + timing.
#
# Phase PREP: extract_weights.py (gguf -> 17.4 GB packed buffer + head_q8
#             + f32 weight files) -> headprep module run (head_q8 -> head_p40)
#             -> pack_head.py (patch the pack's output.weight region)
#             -> make_fixtures.py (zeroed-session fixtures) -> pins
# Phase E   : run_eq_nq.py       - full-walk bit-exactness (G1, 152 pair
#             sites + solo + logits + outputs) + the pre-registered 8-pair
#             gate on card-captured rows (service stopped for the phase)
# Phase G2a : run_service_level.py - fixed prompt to completion on control
#             vs the staged candidate service (in-place program swap,
#             verified restore) + 200-step decode at the 124,434 operating
#             point (secondary metric, reported)
# Phase T   : run_timing_nq.py   - pair-chain span A/B/A: 3 pairs x
#             (A1,B,A2) x 5 replays (service stopped for the phase)
#
# Kill backstop (trap 29): each driver writes <outdir>/STOPPED.flag after it
# stops the service and deletes it after restoring. The ERR trap sees the
# flag, starts the service, undrains, and verifies a real completion before
# aborting. G2a's program swap has its own emergency restore (driver finally
# + the production-hash re-check below).
#
# usage (on [gpu-host]):  window-nq.sh [--prep | --phase-eq | --phase-g2a |
#                                    --phase-t | --all]
set -Eeuo pipefail

ROOT=[user-home]/nqwin
WIN=$ROOT/window                      # window scripts + helpers (staged)
STAGING=$ROOT                        # modules at the root: weights/ etc.
REP=$ROOT/eq-results
RG2=$ROOT/g2a-results
RET=$ROOT/timing-results
SVC=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
PROG=[deploy-root]/Inkling-2-Mini-fp8kv/program/llm.loom
PREP_LOOM=[deploy-root]/Inkling-2-Mini-fp8kv/program/prepare.loom
LOOM_BIN=[deploy-root]/venv03/bin
DEV="amdgpu://$(grep -o 'GPU-[0-9a-f]*' /etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf | head -1)"
GGUF=[deploy-root]/hf-cache/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/ea0c79b2ecd73669e774c8519b79bfabfddbc027/Inkling-2-Mini-UD-Q4_K_XL.gguf
GGUF_SHA=e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15
LOG=$ROOT/logs/window-nq.log
PHASE=all
case "${1:-}" in
  --prep) PHASE=prep ;;
  --phase-eq) PHASE=eq ;;
  --phase-g2a) PHASE=g2a ;;
  --phase-t) PHASE=t ;;
  --all) PHASE=all ;;
esac
mkdir -p "$ROOT/logs"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mark() { echo "=== $(ts) $*" | tee -a "$LOG"; }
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

verify_production() { # $1 = label
  local label=$1 i
  for i in $(seq 1 36); do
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

backstop() { # $1 = context
  local ctx=$1
  if [ -f "$REP/STOPPED.flag" ] || [ -f "$RET/STOPPED.flag" ]; then
    mark "!! $ctx: STOPPED.flag present - a driver died without restoring; starting $SVC"
    timeout 300 sudo -n systemctl start "$SVC" >>"$LOG" 2>&1 || true
    ( cd "$WIN" && python3 -c "import measure_span as ms; ms.undrain()" ) >>"$LOG" 2>&1 || true
  fi
  # program swap backstop: if the live program is not the control's, the
  # driver's emergency restore (or this) must put it back
  local want got
  want=$(python3 -c "import json;print(json.load(open('$STAGING/staging_pins.json'))['program_control'])" 2>/dev/null || true)
  got=$(sha256sum "$PROG" 2>/dev/null | cut -d' ' -f1 || true)
  if [ -n "$want" ] && [ "$got" != "$want" ]; then
    mark "!! $ctx: live program hash is NOT the control's - emergency restore"
    local bk
    bk=$(ls -1t [user-home]/deploy/llm.loom.pre-nq-g2a.* 2>/dev/null | grep -v sha256 | head -1 || true)
    if [ -n "$bk" ] && [ "$(sha256sum "$bk" | cut -d' ' -f1)" = "$want" ]; then
      cp -p "$bk" "$PROG"
      timeout 300 sudo -n systemctl restart "$SVC" >>"$LOG" 2>&1 || true
    fi
  fi
  verify_production "$ctx backstop" || exit 4
  rm -f "$REP/STOPPED.flag" "$RET/STOPPED.flag"
}
trap 'rc=$?; mark "!! trap: window-nq failed (rc=$rc) - backstop"; backstop "trap(rc=$rc)"; exit 3' ERR

# ---------------------------------------------------------------------------
# pre-gates (read-only)
# ---------------------------------------------------------------------------
mark "=== window-nq start (phase=$PHASE) ==="
[ "$(systemctl is-active "$SVC" 2>/dev/null)" = "active" ] || { mark "ABORT: service not active"; exit 2; }
completion_ok || { mark "ABORT: baseline completion failed (nothing changed)"; exit 2; }

python3 - "$STAGING" "$PROG" "$PREP_LOOM" "$GGUF" "$GGUF_SHA" <<'EOF' || { mark "ABORT: pin/hash pre-gate failed"; exit 2; }
import hashlib, json, os, sys
staging, prog, prep, gguf, gguf_sha = sys.argv[1:6]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
assert sha(prog) == "9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504", "live program != control"
assert sha(prep) == "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54", "live prepare moved"
assert sha(gguf) == gguf_sha, "gguf hash moved"
cand = json.load(open(os.path.join(staging, "cand_pin.json")))
assert sha(os.path.join(staging, "cand_program", "llm.loom")) == cand["sha256"], "staged candidate != pinned"
print("[pregate] core hashes verified (program, prepare, gguf, candidate)")
if os.path.exists(os.path.join(staging, "staging_pins.json")):
    pins = json.load(open(os.path.join(staging, "staging_pins.json")))
    for name, want in pins["modules"].items():
        assert sha(os.path.join(staging, name)) == want, f"module pin {name}"
    print("[pregate] module pins verified:", len(pins["modules"]))
else:
    print("[pregate] staging_pins.json absent (first run) - pins made in PREP")
EOF

# target GPU (the service's) has >= 34 GB HBM total: the eq walk's peak
# working set (~27 GB: 17.4 GB pack + 8.8 GB arena + scratch) must fit once
# the service is stopped for the phase. Free-while-service-running is not
# a meaningful gate (the phase stops the service first).
python3 - <<'EOF' || { mark "ABORT: GPU headroom"; exit 2; }
import re, subprocess, sys
uid = subprocess.run(
    ["grep", "-o", "GPU-[0-9a-f]*",
     "/etc/systemd/system/loom-serve-gfx12.service.d/10-variant.conf"],
    capture_output=True, text=True).stdout.split()
assert uid, "service GPU unique id not found in the drop-in"
uid = uid[0].split("-", 1)[1]
up = subprocess.run(["rocm-smi", "--showuniqueid"], capture_output=True,
                    text=True, timeout=60).stdout
idx = None
for line in up.splitlines():
    m = re.match(r"GPU\[(\d+)\]\s*:\s*Unique ID:\s*0x([0-9a-f]+)", line.strip())
    if m and m.group(2) == uid:
        idx = int(m.group(1))
        break
assert idx is not None, f"service GPU {uid} not found by rocm-smi"
out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                     capture_output=True, text=True, timeout=60).stdout
m = re.search(rf"GPU\[{idx}\]\s*:\s*VRAM Total Memory \(B\): (\d+)", out)
assert m, "VRAM total not reported"
total_gib = int(m.group(1)) / 2**30
assert total_gib >= 31.5, f"GPU[{idx}] VRAM total {total_gib:.1f} GiB < 31.5"
print(f"[pregate] GPU[{idx}] ({uid}) VRAM total {total_gib:.1f} GiB")
EOF

# ---------------------------------------------------------------------------
# Phase PREP
# ---------------------------------------------------------------------------
if [ "$PHASE" = "prep" ] || [ "$PHASE" = "all" ]; then
  if [ ! -f "$STAGING/staging_pins.json" ]; then
    mark "--- Phase PREP: weights + fixtures + pins ---"
    [ -f "$GGUF" ] || { mark "ABORT: gguf $GGUF missing"; exit 2; }
    ( cd "$STAGING" && python3 "$WIN/extract_weights.py" "$GGUF" "$STAGING" ) 2>&1 | tee -a "$LOG"
    # headprep is GPU work: the check harness cannot share the card with the
    # live service (probed: KFD queue failure while the service is active).
    # Stop it, run, restore - the E/T phases stop it again on their own.
    was_active=$(systemctl is-active "$SVC" 2>/dev/null || echo unknown)
    python3 -c "
import sys; sys.path.insert(0, '$WIN')
import measure_span as ms
ms.stop_service()
print('[prep] service stopped for headprep')
" 2>&1 | tee -a "$LOG"
    ( cd "$STAGING" && timeout -k 5 900 "$LOOM_BIN/loom-benchmark" headprep.loom \
        --benchmark=@bprep_head --device="$DEV" --measure=dispatch_complete \
        --batch-size=1 --input-ring-count=1 --profile-final-batch=true \
        --file-output-root="$STAGING" \
        --output-format=jsonl --output=/dev/null ) 2>&1 | tail -3 | tee -a "$LOG"
    [ -f "$STAGING/weights/head_p40.npy" ] || { mark "ABORT: head_p40.npy missing"; exit 2; }
    if [ "$was_active" = "active" ]; then
      python3 -c "
import sys; sys.path.insert(0, '$WIN')
import measure_span as ms
ms.restore(True)
print('[prep] service restored after headprep')
" 2>&1 | tee -a "$LOG"
    fi
    ( cd "$STAGING" && python3 "$WIN/pack_head.py" "$STAGING" ) 2>&1 | tee -a "$LOG"
    ( cd "$STAGING" && python3 "$WIN/make_fixtures.py" "$STAGING" ) 2>&1 | tee -a "$LOG"
    python3 - "$STAGING" <<'EOF' 2>&1 | tee -a "$LOG"
import hashlib, json, os, sys
staging = sys.argv[1]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
mods = json.load(open(os.path.join(staging, "modules.json")))["modules"]
man = json.load(open(os.path.join(staging, "extract_manifest.json")))
rename = {"eq_base": "eqmodule_base.loom", "eq_cand": "eqmodule_cand.loom",
          "gate_base": "eqgate_base.loom", "gate_cand": "eqgate_cand.loom",
          "timing_base": "timing_base.loom", "timing_cand": "timing_cand.loom",
          "headprep": "headprep.loom"}
pins = {
    "modules": {rename[k]: v for k, v in mods.items()},
    "program_control": "9a074ca9e0ae3b53755d2cbeab335a0a913a8430585abd650b0bb1bce719e504",
    "program_candidate": json.load(open(os.path.join(staging, "cand_pin.json")))["sha256"],
    "prepare": "3a111c8a5efd8251e3546dd8dddf53d927873cef95058952f89bd7c6502e4d54",
    "files": {
        "weights/packed.npy": man["packed_sha256"],
        "weights/head_q8.npy": man["head_q8"]["sha256"],
        "fixtures/meta.npy": sha(os.path.join(staging, "fixtures/meta.npy")),
        "fixtures/orig.npy": sha(os.path.join(staging, "fixtures/orig.npy")),
        "fixtures/tokens.npy": sha(os.path.join(staging, "fixtures/tokens.npy")),
        "gate_samples.json": sha(os.path.join(staging, "gate_samples.json")),
    },
    "f32": man["f32"],
}
json.dump(pins, open(os.path.join(staging, "staging_pins.json"), "w"), indent=1)
tp = {"modules": {rename["timing_base"]: mods["timing_base"],
                  rename["timing_cand"]: mods["timing_cand"]},
      "pairs": json.load(open(os.path.join(staging, "gate_samples.json")))["timing_samples"]}
json.dump(tp, open(os.path.join(staging, "timing_pins.json"), "w"), indent=1)
print("[prep] staging_pins.json + timing_pins.json written")
EOF
  else
    mark "Phase PREP: staging_pins.json present - re-using staged weights"
  fi
fi

# ---------------------------------------------------------------------------
# Phase E
# ---------------------------------------------------------------------------
if [ "$PHASE" = "eq" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase E: on-card equivalence (G1 + 8-pair gate) ---"
  ( cd "$WIN" && python3 run_eq_nq.py "$STAGING" "$REP" ) 2>&1 | tee -a "$LOG"
fi

# ---------------------------------------------------------------------------
# Phase G2a
# ---------------------------------------------------------------------------
if [ "$PHASE" = "g2a" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase G2a: service-level token stream + 200-step secondary ---"
  ( cd "$WIN" && python3 run_service_level.py "$STAGING" "$RG2" ) 2>&1 | tee -a "$LOG"
fi

# ---------------------------------------------------------------------------
# Phase T
# ---------------------------------------------------------------------------
if [ "$PHASE" = "t" ] || [ "$PHASE" = "all" ]; then
  mark "--- Phase T: pair-chain span timing ---"
  ( cd "$WIN" && python3 run_timing_nq.py "$STAGING" "$RET" ) 2>&1 | tee -a "$LOG"
fi

mark "=== window-nq done (phase=$PHASE) ==="
