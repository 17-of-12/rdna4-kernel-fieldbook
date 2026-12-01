#!/usr/bin/env bash
# run_fuse.sh — fuse-win-20261127 card window driver ([gpu-host]).
#
# Measures the two remaining conv-chain fusions of the deployed 472c4e01...
# program (bundle + moe_pad), per-launch-chain span, §31 methodology:
#   Fusion A (FULL c1024 tail): base 5 dispatches vs fused 2, 8 FULL visits/step
#   Fusion B (c2304 state tail): base 3 dispatches vs fused 2, 88 visits/step
#
# Programs (pinned, in $W/programs/, built by make_cardmods.py on the host):
#   A  = deployed + chan_off fix in dyn/commit c1024 + stat/commit c2304
#   FA = A + Fusion A fused kernels (sconvt_dyn_kv_prep_store, commit_kv)
#   FB = A-deployed + fix in stat/commit c2304 + Fusion B fused kernel
#        (sconvt_stat_add_c2304)
#
# The chan_off fix is the bridge-verified card-module assumption (TARGET/005:
# the deployed kernels do not compile standalone; the t1-convention assume is
# a precondition, not code). All four fixed kernels are byte-pinned in
# pins.json and were compiled standalone on the host before this window.
#
# Fixtures: $W/fixtures_{A,FA,FB} — one stamped dir per program (the §31
# PROGRAM.sha256 gate binds a fixture dir to the program under test). Contents
# are identical (hardlinks); inputs + emulator-bridge byte-exact references
# from gen_fuse_fixtures.py. The bridge already proved base==fused byte-
# identical for a16f, b16p, b16f (new cases) and reused the byte-verified
# apop/b4p cases (a16p == ablation `apop`, b4p == ablation `b4p`).
#
# Stages (each stop/restore of the service is done by measure_span itself):
#   preflight  service active, LIVE sha, cardmod shas, lock free, one completion
#   a0         oracle: A, all 5 base cases, replays=1, byte-exact expectations ON
#   b0         oracle: FA, ffa_fuse cases, replays=1, expectations ON
#   c0         oracle: FB, ffb_fuse cases, replays=1, expectations ON
#   a          a1..a3: A base cases, 5 profiled replays, diagnostic
#   b          b1..b3: FA fused + base (same-run control), 5 replays, diagnostic
#   c          c1..c3: FB fused + base (same-run control), 5 replays, diagnostic
#   hostdiff   on-card A-vs-B byte diff from the per-chain dumps (fused vs
#              base in the same run, plus the cross-program base control)
#   analyze    pre-registered decision rule (see analyze_fuse.py)
#   restore    final service check + one real completion
#
# Dumps: loom-benchmark writes check.file.write.npy output to its own
# /tmp/iree-loom-benchmark/<module-hash> dir (NOT the run dir — sc16's
# hostdiff silently never ran because of this). run_measure copies each case's
# fuseactual_*.npy into $RES/<tag>/ with a case prefix right after the run.
# Dumps are per-chain (_base/_fuse suffix) so both chains can coexist in one
# run without overwriting.
set -u

C2=[user-home]/c2
W=$C2/fusewin
WK=$W/work
RES=$W/results
LOG=$W/logs
PROG_A=$W/programs/A_cardmod.loom
PROG_FA=$W/programs/FA_cardmod.loom
PROG_FB=$W/programs/FB_cardmod.loom
SERVE=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
LIVE_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
A_SHA=2e1bd960223e2650c64d4279fc6f0e4d3c26888819def3ab2488785df8e8baf3
FA_SHA=07f7082bb5871f5b495a76192a31ca404d14892581a6af66683111c48f510978
FB_SHA=d7b165c8d3f128fee32c5175eefd43bb99bb20d0134bbc3dee9ce3d8391ed670

EK_BASE="g_ink_sconv_dyn_c1024,g_ink_sconv_commit_c1024,g_ink_kv_prep_store,g_ink_sconv_stat_c2304,g_ink_sconv_commit_c2304,g_ink_add"
EK_FA="g_ink_sconvt_dyn_kv_prep_store,g_ink_sconv_commit_kv_c1024"
EK_FB="g_ink_sconvt_stat_add_c2304"
CASES_BASE="ffa_base_fresh,ffa_base_pop,ffb_base_t4p,ffb_base_t16p,ffb_base_t16f"

mkdir -p "$RES" "$LOG"

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
size_of() { stat -c%s "$1"; }

one_completion() {
  local tag=$1 t0 t1 body
  t0=$(date +%s.%N)
  body=$(curl -s -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: OK.\"}],\"max_tokens\":24}")
  t1=$(date +%s.%N)
  echo "$body" | python3 -c "
import json, sys
c = json.load(sys.stdin)
ch = c['choices'][0]
print(f\"completion ok: finish={ch['finish_reason']} tokens={c['usage']['completion_tokens']} \"
      f\"prompt={c['usage']['prompt_tokens']} elapsed={float('$t1')-float('$t0'):.2f}s content={ch['message']['content']!r}\")" \
    || { echo "completion FAILED: $body" | head -c 400; return 1; }
}

stage_preflight() {
  local f=$RES/preflight.log
  {
    echo "== preflight $(date -Is) =="
    echo "service: $(systemctl is-active $SERVE)  PID=$(systemctl show $SERVE -p ExecMainPID --value)"
    local lv
    lv=$(find [deploy-root]/Inkling-2-Mini-fp8kv -name 'llm.loom' -exec sha256sum {} \; | head -1 | cut -d' ' -f1)
    echo "live program: $lv"
    [ "$lv" = "$LIVE_SHA" ] || { echo "PREFLIGHT FAIL: live sha $lv != $LIVE_SHA"; exit 1; }
    for p in "$PROG_A:$A_SHA" "$PROG_FA:$FA_SHA" "$PROG_FB:$FB_SHA"; do
      local pf=${p%%:*} want=${p##*:} got
      got=$(sha_of "$pf")
      echo "cardmod: $pf sha=${got:0:16}... size=$(size_of "$pf")"
      [ "$got" = "$want" ] || { echo "PREFLIGHT FAIL: $pf sha mismatch ($got)"; exit 1; }
    done
    # fixture stamps must match their program
    python3 - "$W" <<'EOF' || exit 1
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "work"))
import fixture_program as fpx
W = sys.argv[1]
pairs = [("A", "A_cardmod.loom"), ("FA", "FA_cardmod.loom"), ("FB", "FB_cardmod.loom")]
for tag, prog in pairs:
    d = os.path.join(W, f"fixtures_{tag}")
    sha = fpx.sha256_file(os.path.join(W, "programs", prog))
    v = fpx.check_fixture_program(d, sha, timing=True)
    print(f"fixture stamp {tag}: {v[:16]}... matches {prog}")
EOF
    if fuser /var/lock/loom-bench.lock >/dev/null 2>&1; then
      echo "PREFLIGHT FAIL: /var/lock/loom-bench.lock held"; exit 1
    fi
    echo "gpu lock: free"
    echo "-- resident sessions (recorded; the stop step evicts them, window is exclusive) --"
    curl -s -m 10 -H "X-Loom-Model: $MODEL" "http://127.0.0.1:$PORT/v1/sessions" | python3 -c "
import json, sys
d = json.load(sys.stdin)
sess = d.get('data') or []
print(f\"sessions: {len(sess)}  resident_tokens={sum(s.get('resident_tokens', 0) for s in sess)}\")
for s in sess:
    print(f\"  id={s['id']} pos={s.get('position')} resident={s.get('resident_tokens')} completed={s['counters'].get('completed')} held={d.get('held_requests')}\")"
    echo "-- one real completion on :$PORT --"
    one_completion preflight || exit 1
  } 2>&1 | tee "$f"
  grep -q "PREFLIGHT FAIL" "$f" && return 1
  return 0
}

copy_dumps() { # outdir -> copy each case's fuseactual_*.npy (from the
  # benchmark's /tmp file_output_dir) into the run dir, case-prefixed.
  local out=$1
  local cd case last fod f
  for cd in "$out"/raw/*/; do
    [ -d "$cd" ] || continue
    case=$(basename "$cd")
    last=$(ls "$cd"/r*.jsonl 2>/dev/null | sort -V | tail -1)
    [ -n "$last" ] || continue
    fod=$(python3 - "$last" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except ValueError:
        continue
    if isinstance(d, dict) and d.get("file_output_dir"):
        print(d["file_output_dir"])
        break
EOF
    )
    [ -n "$fod" ] || { echo "[$(basename "$out")] no file_output_dir for $case"; return 1; }
    for f in "$fod"/fuseactual_*.npy; do
      [ -e "$f" ] && cp -f "$f" "$out/${case}_$(basename "$f")"
    done
  done
  ls "$out"/*.npy 2>/dev/null | sed 's#.*/#  dump: #'
  return 0
}

run_measure() { # tag program fuse_env ek cases replays diag fixdir variant
  local tag=$1 prog=$2 fuse=$3 ek=$4 cases=$5 replays=$6 diag=$7 fixdir=$8 variant=$9
  local out=$RES/$tag
  mkdir -p "$out"
  echo "[$tag] $prog fuse=$fuse replays=$replays diag=$diag -> $out"
  ( cd "$WK" && \
    C25_DEPTHS=8192 C25_FUSE="$fuse" C25_EXTRA_KERNELS="$ek" \
    python3 measure_span.py --program "$prog" --fixtures "$fixdir" --out "$out" \
      --replays "$replays" --cases "$cases" --variant "$variant" \
      --allow-context-eviction \
      $([ "$diag" = 1 ] && echo --diagnostic) ) 2>&1 | tee "$LOG/$tag.log"
  local rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] || { echo "[$tag] measure_span rc=$rc - STOP"; return $rc; }
  copy_dumps "$out" || return 1
  echo "[$tag] OK"
  return 0
}

stage_a0() {
  run_measure a0 "$PROG_A" base "$EK_BASE" "$CASES_BASE" 1 0 \
    "$W/fixtures_A" A0_fuse_oracle
}
stage_b0() {
  run_measure b0 "$PROG_FA" ffa "$EK_BASE,$EK_FA" \
    ffa_fuse_fresh,ffa_fuse_pop 1 0 "$W/fixtures_FA" B0_fuse_oracle
}
stage_c0() {
  run_measure c0 "$PROG_FB" ffb "$EK_BASE,$EK_FB" \
    ffb_fuse_t4p,ffb_fuse_t16p,ffb_fuse_t16f 1 0 "$W/fixtures_FB" C0_fuse_oracle
}
stage_a() {
  local i
  for i in 1 2 3; do
    run_measure "a$i" "$PROG_A" base "$EK_BASE" "$CASES_BASE" 5 1 \
      "$W/fixtures_A" A_fuse || return 1
  done
}
stage_b() {
  local i
  for i in 1 2 3; do
    run_measure "b$i" "$PROG_FA" ffa,base "$EK_BASE,$EK_FA" \
      ffa_fuse_fresh,ffa_fuse_pop,ffa_base_fresh,ffa_base_pop 5 1 \
      "$W/fixtures_FA" B_fuse || return 1
  done
}
stage_c() {
  local i
  for i in 1 2 3; do
    run_measure "c$i" "$PROG_FB" ffb,base "$EK_BASE,$EK_FB" \
      ffb_fuse_t4p,ffb_fuse_t16p,ffb_fuse_t16f,ffb_base_t4p,ffb_base_t16p,ffb_base_t16f 5 1 \
      "$W/fixtures_FB" C_fuse || return 1
  done
}

stage_hostdiff() {
  python3 "$WK/hostdiff.py" "$RES" 2>&1 | tee "$LOG/hostdiff.log"
  return ${PIPESTATUS[0]}
}

stage_analyze() {
  python3 "$WK/analyze_fuse.py" "$RES" "$LOG" 2>&1 | tee "$RES/analyze.md"
  return ${PIPESTATUS[0]}
}

stage_restore() {
  local f=$RES/restore.log
  {
    echo "== restore check $(date -Is) =="
    echo "service: $(systemctl is-active $SERVE)  PID=$(systemctl show $SERVE -p ExecMainPID --value)"
    one_completion restore || exit 1
  } 2>&1 | tee "$f"
  grep -q "FAILED" "$f" && return 1
  return 0
}

stage=${1:-}
case $stage in
  preflight) stage_preflight ;;
  a0) stage_a0 ;;
  b0) stage_b0 ;;
  c0) stage_c0 ;;
  a) stage_a ;;
  b) stage_b ;;
  c) stage_c ;;
  hostdiff) stage_hostdiff ;;
  analyze) stage_analyze ;;
  restore) stage_restore ;;
  all)
    stage_preflight || exit 1
    stage_a0 || exit 1
    stage_b0 || exit 1
    stage_c0 || exit 1
    stage_a || exit 1
    stage_b || exit 1
    stage_c || exit 1
    stage_hostdiff || exit 1
    stage_analyze || exit 1
    stage_restore || exit 1
    ;;
  *) echo "usage: $0 {preflight|a0|b0|c0|a|b|c|hostdiff|analyze|restore|all}" >&2; exit 2 ;;
esac
