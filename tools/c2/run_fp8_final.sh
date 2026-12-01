#!/usr/bin/env bash
# FP8 L1 driver — the production program (llm.fp8.loom) through the same gates
# as run_l1_final.sh, with fixtures whose paged span arena is e4m3fn code bytes.
#
# Sequence: build checks (C25_KV=fp8) + module from ~/c2/programs/llm.fp8.loom ->
# loom-test (14 span/swa/paged/layer5 cases at 8192/184000 + 2 combine structural
# gates) -> verify_dequant (numeric gate on dequantized combine output) ->
# drain+stop loom-serve-gfx12 -> loom-benchmark --measure=dispatch_complete
# (5 cases at 184000: lengths 1,2,4,8,16) -> restore service (trap).
#
# KV dtype facts: fp8 span arena = 1 byte per e4m3fn value (1024 B/plane/pos,
# view<8x32x4xf8E4M3>); the SWA ring stays f16 in both programs (byte-identical
# kernel). The reference decodes the stored e4m3fn codes exactly (OCP e4m3fn:
# bias 7, subnormal m*2^-9, 0x7F/0xFF = NaN, sign = bit 7 — calibrated
# empirically on gfx12 against vector.extf), so the span cases are exactness
# gates that include the quantization.
set -Eeuo pipefail

ROOT=[user-home]/c2
SCR=$ROOT/scratch
LOOM=[deploy-root]/venv03/bin
DEV=amdgpu://GPU-df296ae94fa9916a
SVC=loom-serve-gfx12
MODEL=inkling-fp8-4x192k
PROG=[user-home]/c2/programs/llm.fp8.loom
FIX=${1:-$SCR/fixtures-l2-fp8}
TS=$(date +%Y%m%d-%H%M%S)
OUT=$ROOT/results/fp8final-$TS
mkdir -p "$OUT"
ln -sfn "$FIX" "$OUT/fixtures"

say() { echo "[fp8f] $*"; }

restore() {
  say "RESTORE: starting $SVC"
  sudo -n systemctl start "$SVC" || say "WARN: systemctl start $SVC failed"
  local code i
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8402/health" || true)
    [ "$code" = "200" ] && break
    sleep 10
  done
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8402/health" || true)
  if [ "$code" = "200" ]; then
    say "RESTORE: $SVC healthy (HTTP 200)"
    probe=$(curl -s -o /dev/null -w "%{http_code}" -m 120 \
      -X POST "http://127.0.0.1:8402/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"OK\"}],\"max_tokens\":4}" || true)
    say "RESTORE: completion probe HTTP $probe"
  else
    say "RESTORE FAILED: $SVC not healthy (HTTP $code)"
    exit 1
  fi
}
trap 'say "FAILED at line $LINENO (cmd: $BASH_COMMAND)"; restore' ERR

say "program: $PROG"
[ -f "$PROG" ] || { say "missing $PROG"; exit 1; }
say "fixtures: $FIX"
[ -f "$FIX/kv8192_arena.npy" ] || { say "missing $FIX/kv8192_arena.npy"; exit 1; }
[ -f "$FIX/sspan_184000_l1_pm.npy" ] || { say "missing $FIX/sspan_184000_l1_pm.npy"; exit 1; }
# fixture arena must be int8 (e4m3fn codes) for the fp8 program
python3 - "$FIX" <<'PY'
import sys, numpy as np
d = sys.argv[1]
dt = np.load(f"{d}/kv8192_arena.npy", allow_pickle=False).dtype
print(f"[fp8f] kv8192_arena dtype = {dt}")
sys.exit(0 if dt == np.int8 else 1)
PY

say "build checks + module"
export C25_KV=fp8
export C25_DEPTHS=8192,184000
python3 "$SCR/gen_checks25.py" "$OUT/c25_checks.loom"
python3 "$SCR/build_module25.py" "$PROG" "$OUT/c25_checks.loom" "$OUT/module.loom" > "$OUT/build.log" 2>&1
tail -1 "$OUT/build.log" | sed 's/^/[fp8f]   /'
# gate: the built module must actually carry fp8 storage
grep -q f8E4M3 "$OUT/module.loom" || { say "built module has no f8E4M3 storage"; exit 1; }
say "module carries f8E4M3 storage"

# 14 span/swa/paged/layer5 correctness cases + 2 combine structural gates
TEST_CASES="c25_span8192 c25_span184000 c25_swa8192 c25_swa184000 \
  c25_span8192_l1 c25_span8192_l2 c25_span8192_l4 c25_span8192_l8 \
  c25_span184000_l1 c25_span184000_l2 c25_span184000_l4 c25_span184000_l8 \
  c25_span8192_paged c25_span8192_layer5"
COMBINE_CASES="c25_cmb c25_cmb_swa"

say "correctness: $(echo $TEST_CASES | wc -w) span/swa/paged/layer5 + $(echo $COMBINE_CASES | wc -w) combine cases"
fail=0
for c in $TEST_CASES $COMBINE_CASES; do
  say "loom-test @$c"
  # combine cases also write their flat output for verify_dequant.py
  if "$LOOM/loom-test" "$OUT/module.loom" --device="$DEV" --case=@$c \
      --file-output-root="$OUT/fout" > "$OUT/test_$c.log" 2>&1; then
    tail -1 "$OUT/test_$c.log" | sed 's/^/[fp8f]   /'
  else
    fail=1
    say "CORRECTNESS FAILED: @$c"
    tail -25 "$OUT/test_$c.log" | sed 's/^/[fp8f]   /'
  fi
done
if [ "$fail" = "1" ]; then
  say "correctness failures present; restoring service, no benchmarks"
  restore
  exit 1
fi

# numeric gate on the dequantized combine output (codes * d16) — the check
# dialect has no arithmetic, so this runs on the flat dumps written above
say "numeric: verify_dequant (combine)"
if ! python3 "$SCR/verify_dequant.py" "$FIX" "$OUT/fout" cmb cmb_swa > "$OUT/dequant.log" 2>&1; then
  fail=1
  say "DEQUANT FAILED"
  sed 's/^/[fp8f]   /' "$OUT/dequant.log"
fi
if [ "$fail" = "1" ]; then
  say "dequant failures present; restoring service, no benchmarks"
  restore
  exit 1
fi
sed 's/^/[fp8f]   /' "$OUT/dequant.log"
say "all span/swa/paged/layer5/combine correctness gates passed"

# ---- drain + stop -----------------------------------------------------------
say "draining $MODEL"
curl -sf -X POST -H "Content-Type: application/json" -d "{\"model\":\"$MODEL\"}" \
  "http://127.0.0.1:8402/v1/models/drain" -o /dev/null
for i in $(seq 1 60); do
  held=$(curl -s -H "X-Loom-Model: $MODEL" "http://127.0.0.1:8402/v1/sessions" |
    python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('held_requests',0)+d.get('tokenizer_requests',0))" 2>/dev/null || echo 0)
  [ "${held:-1}" = "0" ] && break
  sleep 5
done
say "stopping $SVC"
sudo -n systemctl stop "$SVC"
sleep 8

# ---- benchmarks: lengths 1..16 at 184000 -------------------------------------
BM_CASES="span184000_l1 span184000_l2 span184000_l4 span184000_l8 span184000"
for case in $BM_CASES; do
  say "loom-benchmark @c25bm_$case"
  "$LOOM/loom-benchmark" "$OUT/module.loom" --benchmark=@c25bm_$case \
    --device="$DEV" --measure=dispatch_complete --batch-size=1 --input-ring-count=1 \
    --profile-final-batch=true --output-format=jsonl --output="$OUT/$case.jsonl" > "$OUT/$case.log" 2>&1
done

python3 - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
print()
print("  %-16s %8s %18s %18s %10s" % ("case", "check", "host_p50_ns", "device_p50_ns", "dev_ms"))
for case in ("span184000_l1", "span184000_l2", "span184000_l4", "span184000_l8", "span184000"):
    host = dev = None
    sample_passed = None
    bench_state = None
    for line in open(os.path.join(out, case + ".jsonl")):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("row") == "sample":
            sample_passed = r["sample_result"]["passed"]
        elif r.get("row") == "benchmark":
            b = r.get("benchmark_result") or {}
            bench_state = b.get("state")
            host = ((b.get("measurement") or {}).get("operation_timing_ns") or {}).get("p50")
        elif r.get("row") == "profile_replay":
            dt = r["profile_replay"].get("dispatch_timing") or {}
            dev = ((dt.get("dispatch_distribution") or {}).get("duration_ns") or {}).get("p50")
    ok = "pass" if sample_passed else "FAIL"
    print("  %-16s %8s %18s %18s %10s   bench=%s" % (
        case, ok, host, dev,
        ("%.4f" % (dev / 1e6)) if isinstance(dev, (int, float)) else "n/a", bench_state))
print()
PY

restore
say "done; results in $OUT"
