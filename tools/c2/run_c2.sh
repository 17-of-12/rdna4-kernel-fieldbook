#!/usr/bin/env bash
# C2 driver — per-kernel Flash2 measurement on [gpu-host]'s idle R9700.
#
# Sequence: preflight -> drain+stop loom-serve-gfx12 -> build self-contained module (verbatim
# kernel extraction, kbench pattern) -> loom-test (correctness) -> loom-benchmark --measure=dispatch_complete (15 shapes) ->
# results table -> restore service + HTTP 200 verification.
#
# Inputs (scped from [ci-host] before running): $ROOT/scratch/llm.loom (copy of
# work/llm.new.loom — the f16 program, never the hardlinked package), $ROOT/scratch/checks.loom,
# $ROOT/fixtures/*.npy. All state lives under [user-home]/c2; nothing in [deploy-root] is touched.
set -Eeuo pipefail

ROOT=[user-home]/c2
LOOM=[deploy-root]/venv03/bin
DEV=amdgpu://GPU-df296ae94fa9916a
SVC=loom-serve-gfx12
MODEL=inkling-fp8-4x192k
BASE=$ROOT/scratch
RES=$ROOT/results
TS=$(date +%Y%m%d-%H%M%S)
RUNDIR=$RES/$TS

say() { echo "[c2] $*"; }

# ---- --selftest: fixture-provenance gate paths, offline (no card) ---------
selftest() {
  local T FAIL=0
  T=$(mktemp -d)
  local PY="$ROOT/fixture_program.py"
  [ -f "$PY" ] || PY="$(cd "$(dirname "$0")" && pwd)/fixture_program.py"
  local PROGA="$T/llm.a.loom" PROGB="$T/llm.b.loom"
  printf 'PROG-A%s' "0123456789" > "$PROGA"
  printf 'PROG-B%s' "0123456789" > "$PROGB"
  mkdir -p "$T/fixtures"
  if python3 "$PY" --write "$T/fixtures" --program "$PROGA"; then
    echo "[selftest] ok: stamp written"
  else
    echo "[selftest] FAIL: stamp write refused"; FAIL=1
  fi
  if python3 "$PY" --check "$T/fixtures" --program "$PROGA"; then
    echo "[selftest] ok: matching stamp passes"
  else
    echo "[selftest] FAIL: matching stamp refused"; FAIL=1
  fi
  local out=""
  out=$(python3 "$PY" --check "$T/fixtures" --program "$PROGB" 2>&1) || true
  case "$out" in
    *FIXTURE_PROGRAM_MISMATCH*) echo "[selftest] ok: mismatch refused with named error" ;;
    *) echo "[selftest] FAIL: mismatch not refused: $out"; FAIL=1 ;;
  esac
  mkdir -p "$T/fix_missing"
  out=$(python3 "$PY" --check "$T/fix_missing" --program "$PROGA" 2>&1) || true
  case "$out" in
    *FIXTURE_PROGRAM_MISSING*) echo "[selftest] ok: missing stamp refused with named error" ;;
    *) echo "[selftest] FAIL: missing stamp not refused: $out"; FAIL=1 ;;
  esac
  mkdir -p "$T/fix_unknown"
  python3 "$PY" --write "$T/fix_unknown" >/dev/null
  out=$(python3 "$PY" --check "$T/fix_unknown" --program "$PROGA" 2>&1) || true
  case "$out" in
    *FIXTURE_PROGRAM_UNKNOWN*) echo "[selftest] ok: UNKNOWN stamp refused for timing with named error" ;;
    *) echo "[selftest] FAIL: UNKNOWN stamp not refused: $out"; FAIL=1 ;;
  esac
  rm -rf "$T"
  if [ "$FAIL" -eq 0 ]; then
    echo "run_c2.sh --selftest: PASS"
    return 0
  fi
  echo "run_c2.sh --selftest: FAIL" >&2
  return 1
}

if [ "${1:-}" = "--selftest" ]; then selftest; exit $?; fi

mkdir -p "$BASE" "$RUNDIR"

restore() {
  say "RESTORE: starting $SVC"
  sudo -n systemctl start "$SVC" || say "WARN: systemctl start $SVC failed"
  local code i
  for i in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8402/health" || true)
    if [ "$code" = "200" ]; then break; fi
    sleep 10
  done
  code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8402/health" || true)
  if [ "$code" = "200" ]; then
    say "RESTORE: $SVC healthy (HTTP 200)"
  else
    say "RESTORE FAILED: $SVC not healthy (HTTP $code)"
    exit 1
  fi
}
trap 'say "FAILED at line $LINENO (cmd: $BASH_COMMAND)"; restore' ERR

# ---- 0. preflight ----------------------------------------------------------
[ -f "$BASE/llm.loom" ] || { say "missing $BASE/llm.loom"; exit 1; }
[ -f "$BASE/checks.loom" ] || { say "missing $BASE/checks.loom"; exit 1; }
[ -f "$ROOT/fixtures/kv184000_arena.npy" ] || { say "missing $ROOT/fixtures/kv184000_arena.npy"; exit 1; }
# Fixture provenance gate (RESULTS.md §31): $ROOT/fixtures must carry a
# PROGRAM.sha256 matching $BASE/llm.loom. Refused (named error) BEFORE the
# service is touched: a fixture/program mismatch must never reach the card.
python3 "$ROOT/fixture_program.py" --check "$ROOT/fixtures" --program "$BASE/llm.loom" \
  || { say "REFUSING: fixture/program provenance gate failed (named error above)"; exit 1; }
say "fixture stamp ok ($ROOT/fixtures -> $BASE/llm.loom)"
code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:8402/health" || true)
[ "$code" = "200" ] || { say "service not healthy before start (HTTP $code)"; exit 1; }
say "preflight ok; run dir: $RUNDIR"

# ---- 1. drain + stop -------------------------------------------------------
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
sleep 5
used=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/{print $NF; exit}' || true)
say "GPU0 VRAM used after stop: ${used:-?} bytes (warning only if high)"

# ---- 2. build self-contained module (kbench pattern; verbatim extraction) --------
say "building module"
python3 "$ROOT/build_module.py" "$BASE/llm.loom" "$BASE/checks.loom" "$BASE/module.loom" | tee "$RUNDIR/build.log"
grep -q "ts2_rdna4 sha256 e7ce63eff482e9f909203026a7f3e0c57ceecee0b0bb74c44a5550a16a9ed647" "$RUNDIR/build.log" || { say "ts2 kernel sha mismatch"; exit 1; }
grep -q "partial_rdna4 sha256 db84d7927010c7325e9366524969f3027555b3cc564d3e7e603a334b76e4a24f" "$RUNDIR/build.log" || { say "partial kernel sha mismatch"; exit 1; }

# ---- 3. correctness ---------------------------------------------------------
for c in dec8192 dec8208 dec184000 pre2048 pre8192 par2048; do
  say "loom-test @c2_$c"
  "$LOOM/loom-test" "$BASE/module.loom" --device="$DEV" --case=@c2_"$c" \
    > "$RUNDIR/test_$c.log" 2>&1 || { say "CORRECTNESS FAILED: @c2_$c (see $RUNDIR/test_$c.log)"; cat "$RUNDIR/test_$c.log"; exit 1; }
  tail -3 "$RUNDIR/test_$c.log" | sed 's/^/[c2]   /'
done
say "all correctness cases passed"

# ---- 4. benchmark -----------------------------------------------------------
for c in dec8192 dec8208 dec32768 dec65536 dec98304 dec131072 dec184000 \
         pre2048 pre8192 pre32768 pre65536 pre98304 pre131072 pre184000 \
         par2048 par8192 par32768; do
  say "loom-benchmark @c2bm_$c"
  "$LOOM/loom-benchmark" "$BASE/module.loom" --benchmark=@c2bm_$c \
    --device=$DEV --measure=dispatch_complete --batch-size=64 \
    --output=$RUNDIR/bm_$c.json
done

# ---- 5. table ----------------------------------------------------------------
python3 "$ROOT/make_table.py" "$RUNDIR" "$ROOT/fixtures" | tee "$RUNDIR/table.md"

# ---- 6. restore --------------------------------------------------------------
restore
say "done; results in $RUNDIR"
