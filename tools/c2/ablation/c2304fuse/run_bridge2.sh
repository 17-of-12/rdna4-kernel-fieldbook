#!/usr/bin/env bash
# Fusion-B (c2304 3->2) fused-vs-base equivalence runs under the rocjitsu
# bridge.
#
#   QUAL=[user-home]/rocjitsu-[ci-host] bash run_bridge2.sh [cases...]
#
# For each case runs:
#   base chain : stat_c2304 -> commit_c2304 -> g_ink_add      (3 launches,
#                  the deployed SWA fp tail order, non-gemm mode)
#   fused chain: g_ink_sconvt_stat_add_c2304 -> commit_c2304  (2 launches)
#   (t==1 case) : the deployed t1 twin g_ink_sconv1_stat_add_c2304
#                 (stat+add+commit in one kernel, the program's t==1 path),
#                 as the third reference
# and byte-compares the x outputs and the final arenas (diff_state.py).
# Plugin counter logs are saved per launch into counters/ for the report.
# Exit 0 = all identical.
set -u

INK=[project-home]/projects/inkling
LEAN=[project-home]/projects/lean-kernel
BR="$INK/tools/c2/ablation/c2304fuse"
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
BUNDLE=$INK/tmp/reproduce/bundle/llm.bundle.loom
FUSE_PROG=$BR/llm.c2304fuse.loom
REDUCED=$BR/llm.c2304_base_reduced.loom
OUT=$BR/run
HS=$OUT/hsaco
TIMEOUT=${TIMEOUT:-900}
GUEST=$QUAL/guest
EXTRACT=$LEAN/scripts/rocjitsu-qual/loom-bridge/extract_counters.py

[ -f "$BUNDLE" ] || { echo "missing $BUNDLE" >&2; exit 2; }
# Regenerate both derived programs from the pinned bundle (fail-closed,
# hash-verified patchers).
python3 "$INK/tools/c2/ablation/make_c2304fuse.py" "$BR" "$BUNDLE" >/dev/null || exit 1
python3 "$BR/make_c2304_reduced.py" >/dev/null || exit 1
[ -f "$FUSE_PROG" ] || { echo "missing $FUSE_PROG" >&2; exit 2; }
[ -f "$REDUCED" ] || { echo "missing $REDUCED" >&2; exit 2; }
mkdir -p "$HS"

compile() { # prog root outname
  local prog=$1 root=$2 out=$3
  local src_hash cached_hash
  src_hash=$(sha256sum "$prog" | cut -d' ' -f1)
  if [ -f "$HS/$out" ] && [ -f "$HS/$out.src" ] && \
     [ "$(cat "$HS/$out.src")" = "$src_hash" ]; then
    echo "hsaco: cached $out"
    return
  fi
  echo "hsaco: compiling @$root from $(basename "$prog")"
  "$LOOMC" "$prog" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@$root --output="$HS/$out" || return 1
  echo "$src_hash" > "$HS/$out.src"
  echo "hsaco: ok $out ($(stat -c%s "$HS/$out") B)"
}

# base kernels from the reduced program (t1-convention chan_off assume)
compile "$REDUCED"  g_ink_sconv_stat_c2304        stat.hsaco   || exit 1
compile "$REDUCED"  g_ink_sconv_commit_c2304      commit.hsaco || exit 1
compile "$REDUCED"  g_ink_add                     add.hsaco    || exit 1
compile "$REDUCED"  g_ink_sconv1_stat_add_c2304   t1B.hsaco    || exit 1
# fused kernel from the fused program (clean assumes already)
compile "$FUSE_PROG" g_ink_sconvt_stat_add_c2304   fusedB.hsaco || exit 1

run_step() { # workdir specfile basekernel
  local W=$1 S=$2 K=$3
  QUAL=$QUAL bash "$LEAN/scripts/rocjitsu-qual/loom-bridge/run_bridge.sh" "$W" "$W/$S.json" "$TIMEOUT" \
    || { echo "STEP FAILED: $W/$S" >&2; return 1; }
  mkdir -p "$W/counters"
  rm -rf "$W/counters/$S"
  cp -r "$GUEST/plugin-out" "$W/counters/$S"
  python3 "$EXTRACT" "$W/counters/$S" "$K" > "$W/counters/$S.counters.json" \
    || echo "counter extract failed for $S/$K" >&2
}

CASES=("$@")
[ ${#CASES[@]} -gt 0 ] || CASES=(b2f b4p b1p)

rc=0
for case in "${CASES[@]}"; do
  W=$OUT/$case
  echo "=== case $case ==="
  rm -rf "$W"
  python3 "$BR/gen_bridge2_inputs.py" "$W" "$case" --hsaco-dir "$HS" >/dev/null || { rc=1; continue; }

  run_step "$W" spec_base_stat    g_ink_sconv_stat_c2304       || rc=1
  run_step "$W" spec_base_commit  g_ink_sconv_commit_c2304     || rc=1
  run_step "$W" spec_base_add     g_ink_add                    || rc=1
  run_step "$W" spec_fused_B      g_ink_sconvt_stat_add_c2304  || rc=1
  run_step "$W" spec_fused_commit g_ink_sconv_commit_c2304     || rc=1

  echo "--- $case: compare base(3-launch) vs fused(2-launch)"
  python3 "$BR/diff_state.py" "$W/x_base.raw" "$W/x_fused.raw" \
    "$W/arena_c.raw" "$W/arena_fused.raw" "$case: base vs fused" || rc=1

  if [ "$case" = "b1p" ]; then
    run_step "$W" spec_t1         g_ink_sconv1_stat_add_c2304  || rc=1
    echo "--- b1p: compare base(3-launch) vs deployed t1 twin"
    python3 "$BR/diff_state.py" "$W/x_base.raw" "$W/x_t1.raw" \
      "$W/arena_c.raw" "$W/arena_t1.raw" "b1p: base vs deployed t1 twin" || rc=1
  fi
done
echo "=== bridge2 (c2304) done rc=$rc ==="
exit $rc
