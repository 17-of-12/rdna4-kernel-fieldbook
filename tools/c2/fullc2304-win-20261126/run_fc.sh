#!/usr/bin/env bash
# run_fc.sh — fullc2304-win-20261126 card window driver ([gpu-host]).
#
# Oracle-gated byte-exact run of the fullc2304 COMPOSITE (deployed
# 472c4e01... + FULL c1024 tail 5->2 + c2304 tail 3->2; RESULTS §39/§40,
# both SHIP) against the §39/§40 card case set, ONE run carrying both
# fused chains AND their base chains (the composite contains every
# kernel, so a single module runs all 10 cases):
#
#   C25_FUSE=base,ffa,ffb -> 10 check cases:
#     ffa_base_fresh  ffa_base_pop          (A base chain, 5 dispatches)
#     ffa_fuse_fresh  ffa_fuse_pop          (A fused chain,  2 dispatches)
#     ffb_base_t4p    ffb_base_t16p         (B base chain,  3 dispatches)
#     ffb_base_t16f                              t4p/t16p/t16f
#     ffb_fuse_t4p    ffb_fuse_t16p             (B fused chain, 2 dispatches)
#     ffb_fuse_t16f
#
# Non-diagnostic (oracle) mode: every case gates byte-exact equality
# against the emulator-bridge references (fuse_*_ref_arena / ref_x). The
# t=16 cases (ffa_*_pop, ffb_*_t16*) double as the decode-path
# confirmation at the card's t=16 shape.
#
# Stages (each stop/restore of the service is done by measure_span itself):
#   preflight  service active, LIVE sha, cardmod sha, fixture stamp,
#              lock free, one completion
#   fc0        the 10-case oracle run (replays=1, expectations ON)
#   restore    final service check + one real completion
set -u

C2=[user-home]/c2
W=$C2/fullc2304win
WK=$W/work
RES=$W/results
LOG=$W/logs
PROG_FC=$W/programs/FC_cardmod.loom
SERVE=loom-serve-gfx12
PORT=8402
MODEL=inkling-fp8-4x192k
LIVE_SHA=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
FC_SHA=f73dc75670936c31534f0ae8aadfcd10443d5e307e78f69324eb2aeaad780f75

# base chains (6) + fused A (2) + fused B (1): everything the 10 cases launch
EK="g_ink_sconv_dyn_c1024,g_ink_sconv_commit_c1024,g_ink_kv_prep_store,g_ink_sconv_stat_c2304,g_ink_sconv_commit_c2304,g_ink_add,g_ink_sconvt_dyn_kv_prep_store,g_ink_sconv_commit_kv_c1024,g_ink_sconvt_stat_add_c2304"
CASES_ALL="ffa_base_fresh,ffa_base_pop,ffa_fuse_fresh,ffa_fuse_pop,ffb_base_t4p,ffb_base_t16p,ffb_base_t16f,ffb_fuse_t4p,ffb_fuse_t16p,ffb_fuse_t16f"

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
    local got
    got=$(sha_of "$PROG_FC")
    echo "cardmod: $PROG_FC sha=${got:0:16}... size=$(size_of "$PROG_FC")"
    [ "$got" = "$FC_SHA" ] || { echo "PREFLIGHT FAIL: cardmod sha mismatch ($got)"; exit 1; }
    python3 - "$W" <<'EOF' || exit 1
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "work"))
import fixture_program as fpx
W = sys.argv[1]
sha = fpx.sha256_file(os.path.join(W, "programs", "FC_cardmod.loom"))
v = fpx.check_fixture_program(os.path.join(W, "fixtures_FC"), sha, timing=True)
print(f"fixture stamp FC: {v[:16]}... matches FC_cardmod.loom")
EOF
    if fuser /var/lock/loom-bench.lock >/dev/null 2>&1; then
      echo "PREFLIGHT FAIL: /var/lock/loom-bench.lock held"; exit 1
    fi
    echo "gpu lock: free"
    echo "-- one real completion on :$PORT --"
    one_completion preflight || exit 1
  } 2>&1 | tee "$f"
  grep -q "PREFLIGHT FAIL" "$f" && return 1
  return 0
}

run_measure() { # tag fuse ek cases replays
  local tag=$1 fuse=$2 ek=$3 cases=$4 replays=$5
  local out=$RES/$tag
  mkdir -p "$out"
  echo "[$tag] $PROG_FC fuse=$fuse replays=$replays -> $out"
  ( cd "$WK" && \
    C25_DEPTHS=8192 C25_FUSE="$fuse" C25_EXTRA_KERNELS="$ek" \
    python3 measure_span.py --program "$PROG_FC" --fixtures "$W/fixtures_FC" --out "$out" \
      --replays "$replays" --cases "$cases" --variant FC_fc_oracle \
      --allow-context-eviction ) 2>&1 | tee "$LOG/$tag.log"
  local rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] || { echo "[$tag] measure_span rc=$rc - STOP"; return $rc; }
  echo "[$tag] OK"
  return 0
}

stage_fc0() {
  run_measure fc0 base,ffa,ffb "$EK" "$CASES_ALL" 1
}

stage_restore() {
  local f=$RES/restore.log
  {
    echo "== restore check $(date -Is) =="
    echo "service: $(systemctl is-active $SERVE)  PID=$(systemctl show $SERVE -p ExecMainPID --value)"
    echo "live program: $(find [deploy-root]/Inkling-2-Mini-fp8kv -name 'llm.loom' -exec sha256sum {} \; | head -1 | cut -d' ' -f1)"
    one_completion restore || exit 1
  } 2>&1 | tee "$f"
  grep -q "FAILED" "$f" && return 1
  return 0
}

stage=${1:-}
case $stage in
  preflight) stage_preflight ;;
  fc0) stage_fc0 ;;
  restore) stage_restore ;;
  all)
    stage_preflight || exit 1
    stage_fc0 || exit 1
    stage_restore || exit 1
    ;;
  *) echo "usage: $0 {preflight|fc0|restore|all}" >&2; exit 2 ;;
esac
