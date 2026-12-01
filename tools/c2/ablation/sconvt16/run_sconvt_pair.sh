#!/usr/bin/env bash
# sconv t-in-[2,63] fused-vs-base equivalence runs under the rocjitsu bridge.
#
#   QUAL=[user-home]/rocjitsu-[ci-host] bash run_sconvt_pair.sh [cases...]
#
# Compiles ring_store and the t==1 kernel from tmp/reproduce/guarded.loom,
# stat/commit from the reduced program (the deployed originals don't compile
# standalone - TARGET/005 on the raw chan_off cast), and the fused kernels
# from tmp/reproduce/sconvt16/llm.sconvtfuse.loom (pinned input, verified by
# the patcher), then for each case runs:
#   base chain : stat_k -> commit_k -> stat_v -> commit_v -> ring_store
#   fused chain: A (g_ink_sconvt_swa_kv_prep_store) -> B (g_ink_sconv_commit_kv_c1024)
#   (t1 case)  : the deployed t==1 kernel g_ink_sconv1_swa_kv_prep_store
# and byte-compares the final arenas (diff_arena.py). Exit 0 = all identical.
set -u

INK=[project-home]/projects/inkling
LEAN=[project-home]/projects/lean-kernel
BR="$INK/tools/c2/ablation/sconvt16"
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
BASE_PROG=$INK/tmp/reproduce/guarded.loom
FUSE_PROG=$INK/tmp/reproduce/sconvt16/llm.sconvtfuse.loom
OUT=$BR/run
HS=$OUT/hsaco
TIMEOUT=${TIMEOUT:-900}

[ -f "$BASE_PROG" ] || { echo "missing $BASE_PROG" >&2; exit 2; }
[ -f "$FUSE_PROG" ] || { echo "missing $FUSE_PROG (run the patcher first)" >&2; exit 2; }
# stat/commit don't compile standalone from the deployed program (raw
# %chan_off_arg cast, TARGET/005) - the base chain uses the reduced program
# (t1-convention chan_off assume; see make_sconvt_reduced.py). regenerating
# is cheap and pinned, so always do it before compiling.
REDUCED=$BR/llm.sconvt_base_reduced.loom
python3 "$BR/make_sconvt_reduced.py" >/dev/null || exit 1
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

compile "$REDUCED" g_ink_sconv_stat_c1024 stat.hsaco || exit 1
compile "$REDUCED" g_ink_sconv_commit_c1024 commit.hsaco || exit 1
compile "$BASE_PROG" g_ink_kv_prep_store_swa_ring ring_store.hsaco || exit 1
compile "$BASE_PROG" g_ink_sconv1_swa_kv_prep_store t1.hsaco || exit 1
compile "$FUSE_PROG" g_ink_sconvt_swa_kv_prep_store sconvt_A.hsaco || exit 1
compile "$FUSE_PROG" g_ink_sconv_commit_kv_c1024 sconvt_B.hsaco || exit 1

run_step() { # workdir specfile
  QUAL=$QUAL bash "$LEAN/scripts/rocjitsu-qual/loom-bridge/run_bridge.sh" "$1" "$1/$2" "$TIMEOUT"
}

CASES=("$@")
[ ${#CASES[@]} -gt 0 ] || CASES=(pop fresh t1)

rc=0
for case in "${CASES[@]}"; do
  W=$OUT/$case
  echo "=== case $case ==="
  rm -rf "$W"
  python3 "$BR/gen_sconvt_inputs.py" "$W" "$case" --hsaco-dir "$HS" >/dev/null || { rc=1; continue; }

  for s in spec_base_stat_k spec_base_commit_k spec_base_stat_v spec_base_commit_v \
           spec_base_ring_store spec_fused_A spec_fused_B; do
    echo "--- $case: $s"
    run_step "$W" "$s.json" || { echo "STEP FAILED: $case/$s" >&2; rc=1; }
  done
  if [ "$case" = "t1" ]; then
    echo "--- $case: spec_t1_fused"
    run_step "$W" "spec_t1_fused.json" || { echo "STEP FAILED: $case/spec_t1_fused" >&2; rc=1; }
  fi

  echo "--- $case: compare"
  python3 "$BR/diff_arena.py" "$W/arena_base.raw" "$W/arena_fused.raw" \
    "$case: base(5-launch) vs fused(2-launch)" || rc=1
  if [ "$case" = "t1" ]; then
    python3 "$BR/diff_arena.py" "$W/arena_base.raw" "$W/arena_t1.raw" \
      "t1: base(5-launch) vs deployed t==1 kernel" || rc=1
  fi
done
echo "=== sconvt pair done rc=$rc ==="
exit $rc
