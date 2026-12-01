#!/usr/bin/env bash
# Fusion-A (FULL 5->2) fused-vs-base equivalence runs under the rocjitsu
# bridge.
#
#   QUAL=[user-home]/rocjitsu-[ci-host] bash run_fullfuse_pair.sh [cases...]
#
# For each case runs:
#   base chain : dyn_k -> commit_k -> dyn_v -> commit_v -> kv_prep_store
               (5 launches, the deployed FULL-path order)
#   fused chain: g_ink_sconvt_dyn_kv_prep_store -> commit_kv    (2 launches)
#   (t==1 case) : the deployed t1 twin g_ink_sconv1_dyn_kv_prep_store
#                 (dyn+commit+store in one kernel, the program's t==1 path),
#                 as the third reference
# and byte-compares the final arenas (diff_arena.py). Plugin counter logs
# are saved per launch into counters/ for the report.
# Exit 0 = all identical.
set -u

INK=[project-home]/projects/inkling
LEAN=[project-home]/projects/lean-kernel
BR="$INK/tools/c2/ablation/fullfuse"
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
BUNDLE=$INK/tmp/reproduce/bundle/llm.bundle.loom
FUSE_PROG=$BR/llm.fullfuse.loom
OUT=$BR/run
HS=$OUT/hsaco
TIMEOUT=${TIMEOUT:-900}
GUEST=$QUAL/guest
EXTRACT=$LEAN/scripts/rocjitsu-qual/loom-bridge/extract_counters.py

[ -f "$BUNDLE" ] || { echo "missing $BUNDLE" >&2; exit 2; }
# Regenerate the fused program from the pinned bundle (the patcher is
# fail-closed and verifies the input hash).
python3 "$INK/tools/c2/ablation/make_fullfuse.py" "$BR" "$BUNDLE" >/dev/null || exit 1
[ -f "$FUSE_PROG" ] || { echo "missing $FUSE_PROG" >&2; exit 2; }
# dyn/commit don't compile standalone from the bundle (raw %chan_off_arg
# cast, TARGET/005) - the base chain uses the reduced program
# (t1-convention chan_off assume; see make_fullfuse_reduced.py).
REDUCED=$BR/llm.fullfuse_base_reduced.loom
python3 "$BR/make_fullfuse_reduced.py" >/dev/null || exit 1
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

compile "$REDUCED"  g_ink_sconv_dyn_c1024         dyn.hsaco    || exit 1
compile "$REDUCED"  g_ink_sconv_commit_c1024      commit16.hsaco || exit 1
compile "$REDUCED"  g_ink_sconv_commit_kv_c1024   commit.hsaco || exit 1
compile "$BUNDLE"   g_ink_kv_prep_store           store.hsaco  || exit 1
compile "$BUNDLE"   g_ink_sconv1_dyn_kv_prep_store t1A.hsaco   || exit 1
compile "$FUSE_PROG" g_ink_sconvt_dyn_kv_prep_store fusedA.hsaco || exit 1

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
[ ${#CASES[@]} -gt 0 ] || CASES=(afresh apop at1)

rc=0
for case in "${CASES[@]}"; do
  W=$OUT/$case
  echo "=== case $case ==="
  rm -rf "$W"
  python3 "$BR/gen_fullfuse_inputs.py" "$W" "$case" --hsaco-dir "$HS" >/dev/null || { rc=1; continue; }
  slot=$(python3 -c "import json;print(json.load(open('$W/manifest.json'))['slot'])")
  fslot=$(python3 -c "import json;print(json.load(open('$W/manifest.json'))['fslot'])")

  run_step "$W" spec_base_dyn_k     g_ink_sconv_dyn_c1024        || rc=1
  run_step "$W" spec_base_commit_k  g_ink_sconv_commit_c1024     || rc=1
  run_step "$W" spec_base_dyn_v     g_ink_sconv_dyn_c1024        || rc=1
  run_step "$W" spec_base_commit_v  g_ink_sconv_commit_c1024     || rc=1
  run_step "$W" spec_base_store     g_ink_kv_prep_store          || rc=1
  run_step "$W" spec_fused_A        g_ink_sconvt_dyn_kv_prep_store || rc=1
  run_step "$W" spec_fused_commit   g_ink_sconv_commit_kv_c1024  || rc=1

  echo "--- $case: compare base(5-launch) vs fused(2-launch)"
  python3 "$BR/diff_arena.py" "$W/arena_base.raw" "$W/arena_fused.raw" \
    "$slot" "$fslot" "$case: base vs fused" || rc=1

  if [ "$case" = "at1" ]; then
    run_step "$W" spec_t1       g_ink_sconv1_dyn_kv_prep_store  || rc=1
    echo "--- at1: compare base(5-launch) vs deployed t1 twin"
    python3 "$BR/diff_arena.py" "$W/arena_base.raw" "$W/arena_t1.raw" \
      "$slot" "$fslot" "at1: base vs deployed t1 twin" || rc=1
  fi
done
echo "=== fullfuse pair done rc=$rc ==="
exit $rc
