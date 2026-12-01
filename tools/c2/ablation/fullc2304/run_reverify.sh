#!/usr/bin/env bash
# run_reverify.sh — composition re-verification for the fullc2304 composite.
#
# The composite = deployed 472c4e01... + Fusion A (FULL c1024 tail 5->2,
# RESULTS §39) + Fusion B (c2304 tail 3->2, RESULTS §40). Each fusion was
# bridge-verified standalone (tools/c2/ablation/fullfuse, c2304fuse) on the
# BUNDLE base. This runner re-proves BOTH gates on the COMPOSED program:
#
#   GATE 1  composition equivalence: for each fusion, the FUSED chain
#           compiled FROM THE COMPOSITE is byte-identical (arena / x +
#           ring) to the BASE chain compiled FROM THE DEPLOYED PROGRAM
#           (via the t1-convention chan_off reduced program, TARGET/005),
#           on the same deterministic inputs. The fusions touch different
#           buffers (c1024 k/v planes vs the c2304 fp ring) - this proves
#           rather than assumes that composing them keeps each arena
#           byte-identical. The t==1 cases additionally bound the deployed
#           t1 twin as a third reference.
#   GATE 2  emulator counts: per-dispatch wave_instructions / global
#           instructions / workgroups (plugin counters, host sim) for the
#           base and fused chains of each fusion at t = 2/4/16/1, the
#           per-visit deltas, and the per-decode-step totals (8 FULL
#           visits, 88 c2304 tails). Plus the static launch census
#           (deployed vs composite).
#
# Usage:
#   QUAL=[user-home]/rocjitsu-[ci-host] bash run_reverify.sh [ff|cf|all]
#
# Exit 0 iff every bridge run succeeded and every byte comparison passed.
set -u

INK=[project-home]/projects/inkling
LEAN=[project-home]/projects/lean-kernel
BR="$INK/tools/c2/ablation/fullc2304"
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
OUT=$BR/run
HS=$OUT/hsaco
TIMEOUT=${TIMEOUT:-900}
GUEST=$QUAL/guest
EXTRACT=$LEAN/scripts/rocjitsu-qual/loom-bridge/extract_counters.py

LIVE=$INK/tmp/reproduce/moe_pad/llm.moe_pad.loom
FULL=$BR/programs/llm.fullc2304-full.loom
COMP=$BR/programs/llm.fullc2304.loom
PIN_LIVE=472c4e015ad0d6ef6677bd453c2e41d5b64373f5d0f235dfa116811088f960ae
PIN_FULL=6f5f22d488a98d474762a0cef9c79f55bd9f078f00b57a4715eeebb43fa43f0b
PIN_COMP=9bcdfe186111f89a68fa7e1a3755c7cdf0b08e0f4d1bbab1292a0c729d7672fb
FF=$INK/tools/c2/ablation/fullfuse
CF=$INK/tools/c2/ablation/c2304fuse

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# ---- programs: regenerate the composed chain, fail-closed ------------------
[ -f "$LIVE" ] || { echo "missing deployed base: $LIVE" >&2; exit 2; }
[ "$(sha_of "$LIVE")" = "$PIN_LIVE" ] || { echo "ABORT: live base sha $(sha_of "$LIVE") != $PIN_LIVE" >&2; exit 2; }
mkdir -p "$BR/programs"
if [ ! -f "$FULL" ] || [ "$(sha_of "$FULL")" != "$PIN_FULL" ]; then
  PIN_SHA="$PIN_LIVE" python3 "$INK/tools/c2/ablation/make_fullfuse.py" "$BR/programs" "$LIVE" >/dev/null \
    || { echo "ABORT: fullfuse patcher refused the live base" >&2; exit 2; }
  mv "$BR/programs/llm.fullfuse.loom" "$FULL"
fi
[ "$(sha_of "$FULL")" = "$PIN_FULL" ] || { echo "ABORT: full sha $(sha_of "$FULL") != $PIN_FULL" >&2; exit 2; }
if [ ! -f "$COMP" ] || [ "$(sha_of "$COMP")" != "$PIN_COMP" ]; then
  PIN_SHA="$PIN_FULL" python3 "$INK/tools/c2/ablation/make_c2304fuse.py" "$BR/programs" "$FULL" >/dev/null \
    || { echo "ABORT: c2304fuse patcher refused the full program" >&2; exit 2; }
  mv "$BR/programs/llm.c2304fuse.loom" "$COMP"
fi
[ "$(sha_of "$COMP")" = "$PIN_COMP" ] || { echo "ABORT: composite sha $(sha_of "$COMP") != $PIN_COMP" >&2; exit 2; }
echo "programs: live=$PIN_LIVE full=$(sha_of "$FULL") composite=$(sha_of "$COMP")"

# ---- reduced base programs (from the DEPLOYED program, TARGET/005 fix) -----
python3 "$BR/make_live_reduced_fullfuse.py" >/dev/null || exit 2
python3 "$BR/make_live_reduced_c2304.py"  >/dev/null || exit 2
cmp -s "$BR/llm.fullfuse_base_reduced.loom" "$FF/llm.fullfuse_base_reduced.loom" \
  || { echo "ABORT: live-reduced fullfuse program differs from the bundle-derived one" >&2; exit 2; }
cmp -s "$BR/llm.c2304_base_reduced.loom" "$CF/llm.c2304_base_reduced.loom" \
  || { echo "ABORT: live-reduced c2304 program differs from the bundle-derived one" >&2; exit 2; }
echo "reduced base programs: byte-identical to the bundle-derived siblings (provenance carries over)"

RED_FF=$BR/llm.fullfuse_base_reduced.loom
RED_CF=$BR/llm.c2304_base_reduced.loom

# ---- HSACOs (SDK 0.3.0, gfx1201; src-hash cached) ---------------------------
mkdir -p "$HS/ff" "$HS/cf"
compile() { # hsacodir prog root outname
  local dir=$1 prog=$2 root=$3 out=$4
  local src_hash
  src_hash=$(sha256sum "$prog" | cut -d' ' -f1)
  if [ -f "$dir/$out" ] && [ -f "$dir/$out.src" ] && [ "$(cat "$dir/$out.src")" = "$src_hash" ]; then
    echo "hsaco: cached $(basename "$dir")/$out"
    return 0
  fi
  echo "hsaco: compiling @$root from $(basename "$prog")"
  "$LOOMC" "$prog" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@$root --output="$dir/$out" || return 1
  echo "$src_hash" > "$dir/$out.src"
  echo "hsaco: ok $(basename "$dir")/$out ($(stat -c%s "$dir/$out") B)"
}

# Fusion A (hsaco/ff): base chain from the reduced LIVE program; store + t1
# twin clean from the LIVE program; fused kernel from THE COMPOSITE.
compile "$HS/ff" "$RED_FF"  g_ink_sconv_dyn_c1024         dyn.hsaco    || exit 1
compile "$HS/ff" "$RED_FF"  g_ink_sconv_commit_c1024      commit16.hsaco || exit 1
compile "$HS/ff" "$RED_FF"  g_ink_sconv_commit_kv_c1024   commit.hsaco || exit 1
compile "$HS/ff" "$LIVE"    g_ink_kv_prep_store           store.hsaco  || exit 1
compile "$HS/ff" "$LIVE"    g_ink_sconv1_dyn_kv_prep_store t1A.hsaco   || exit 1
compile "$HS/ff" "$COMP"    g_ink_sconvt_dyn_kv_prep_store fusedA.hsaco || exit 1
# Fusion B (hsaco/cf): base chain from the reduced LIVE program; fused kernel
# from THE COMPOSITE.
compile "$HS/cf" "$RED_CF"  g_ink_sconv_stat_c2304        stat.hsaco   || exit 1
compile "$HS/cf" "$RED_CF"  g_ink_sconv_commit_c2304      commit.hsaco || exit 1
compile "$HS/cf" "$RED_CF"  g_ink_add                     add.hsaco    || exit 1
compile "$HS/cf" "$RED_CF"  g_ink_sconv1_stat_add_c2304   t1B.hsaco    || exit 1
compile "$HS/cf" "$COMP"    g_ink_sconvt_stat_add_c2304   fusedB.hsaco || exit 1

run_step() { # hsacodir workdir specfile kernel
  local H=$1 W=$2 S=$3 K=$4
  QUAL=$QUAL bash "$LEAN/scripts/rocjitsu-qual/loom-bridge/run_bridge.sh" "$W" "$W/$S.json" "$TIMEOUT" \
    || { echo "STEP FAILED: $W/$S" >&2; return 1; }
  mkdir -p "$W/counters"
  rm -rf "$W/counters/$S"
  cp -r "$GUEST/plugin-out" "$W/counters/$S"
  python3 "$EXTRACT" "$W/counters/$S" "$K" > "$W/counters/$S.counters.json" \
    || echo "counter extract failed for $S/$K" >&2
  return 0
}

rc=0

run_ff() {
  local case=$1 W=$2
  echo "=== [ff] case $case ==="
  rm -rf "$W"
  python3 "$FF/gen_fullfuse_inputs.py" "$W" "$case" --hsaco-dir "$HS/ff" >/dev/null || { rc=1; return; }
  local slot fslot
  slot=$(python3 -c "import json;print(json.load(open('$W/manifest.json'))['slot'])")
  fslot=$(python3 -c "import json;print(json.load(open('$W/manifest.json'))['fslot'])")

  run_step "$HS/ff" "$W" spec_base_dyn_k     g_ink_sconv_dyn_c1024        || rc=1
  run_step "$HS/ff" "$W" spec_base_commit_k  g_ink_sconv_commit_c1024     || rc=1
  run_step "$HS/ff" "$W" spec_base_dyn_v     g_ink_sconv_dyn_c1024        || rc=1
  run_step "$HS/ff" "$W" spec_base_commit_v  g_ink_sconv_commit_c1024     || rc=1
  run_step "$HS/ff" "$W" spec_base_store     g_ink_kv_prep_store          || rc=1
  run_step "$HS/ff" "$W" spec_fused_A        g_ink_sconvt_dyn_kv_prep_store || rc=1
  run_step "$HS/ff" "$W" spec_fused_commit   g_ink_sconv_commit_kv_c1024  || rc=1

  echo "--- [ff] $case: composite fused(2) vs deployed base(5)"
  python3 "$FF/diff_arena.py" "$W/arena_base.raw" "$W/arena_fused.raw" \
    "$slot" "$fslot" "$case: composite fused vs deployed base" || rc=1

  if [ "$case" = "at1" ]; then
    run_step "$HS/ff" "$W" spec_t1       g_ink_sconv1_dyn_kv_prep_store  || rc=1
    echo "--- [ff] at1: deployed t1 twin (third reference)"
    python3 "$FF/diff_arena.py" "$W/arena_base.raw" "$W/arena_t1.raw" \
      "$slot" "$fslot" "at1: deployed t1 twin vs deployed base" || rc=1
  fi
}

run_cf() {
  local case=$1 W=$2
  echo "=== [cf] case $case ==="
  rm -rf "$W"
  python3 "$BR/gen_bridge2_live.py" "$W" "$case" --hsaco-dir "$HS/cf" >/dev/null || { rc=1; return; }

  run_step "$HS/cf" "$W" spec_base_stat    g_ink_sconv_stat_c2304       || rc=1
  run_step "$HS/cf" "$W" spec_base_commit  g_ink_sconv_commit_c2304     || rc=1
  run_step "$HS/cf" "$W" spec_base_add     g_ink_add                    || rc=1
  run_step "$HS/cf" "$W" spec_fused_B      g_ink_sconvt_stat_add_c2304  || rc=1
  run_step "$HS/cf" "$W" spec_fused_commit g_ink_sconv_commit_c2304     || rc=1

  echo "--- [cf] $case: composite fused(2) vs deployed base(3)"
  python3 "$CF/diff_state.py" "$W/x_base.raw" "$W/x_fused.raw" \
    "$W/arena_c.raw" "$W/arena_fused.raw" "$case: composite fused vs deployed base" || rc=1

  if [ "$case" = "b1p" ]; then
    run_step "$HS/cf" "$W" spec_t1         g_ink_sconv1_stat_add_c2304  || rc=1
    echo "--- [cf] b1p: deployed t1 twin (third reference)"
    python3 "$CF/diff_state.py" "$W/x_base.raw" "$W/x_t1.raw" \
      "$W/arena_c.raw" "$W/arena_t1.raw" "b1p: deployed t1 twin vs deployed base" || rc=1
  fi
}

what=${1:-all}
case "$what" in
  ff)  for case in afresh apop at1;    do run_ff "$case" "$OUT/ff/$case"; done ;;
  cf)  for case in b2f b4p b16p b16f b1p; do run_cf "$case" "$OUT/cf/$case"; done ;;
  all) for case in afresh apop at1;    do run_ff "$case" "$OUT/ff/$case"; done
       for case in b2f b4p b16p b16f b1p; do run_cf "$case" "$OUT/cf/$case"; done ;;
  *) echo "usage: $0 [ff|cf|all]" >&2; exit 2 ;;
esac

# ---- summarize counters + census --------------------------------------------
python3 "$BR/summarize_reverify.py" "$OUT" "$LIVE" "$COMP" || rc=1

echo "=== fullc2304 reverify done rc=$rc ==="
exit $rc
