#!/usr/bin/env bash
# T1 level-1 combine: f32 intermediate diagnostic. Builds the diagnostic
# program (base combine + merge with the Q8 epilogue replaced by an f32
# store), compiles the three roots, runs the base dispatch and the
# l1+merge chain on the bridge for both s_eff shapes, and compares the
# pre-quantization activations.
#
#   bash run_comb_l1_diag.sh         # after run_comb_l1_bridge.sh (fixtures)
#
# Outputs under [user-home]/t1/combl1/diag:
#   comb_l1_diag.loom, s<0|1>/{diag_base,diag_l1,diag_merge}/
#   logs_diag_{base,l1,merge}_s<0|1>/, f32_diff_s<0|1>.json
set -euo pipefail
ABL=[project-home]/projects/inkling/tools/c2/ablation
BRIDGE=[project-home]/projects/lean-kernel/scripts/rocjitsu-qual/loom-bridge
LOOM=[user-home]/loom-0.3.0/.venv/bin/loom-compile
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
GUEST=$QUAL/guest
WORK=${WORK:-[user-home]/t1/combl1}
DIAG=$WORK/diag
PATCHED=${PATCHED:-$WORK/llm.comb_l1.loom}
TIMEOUT=${TIMEOUT:-600}
mkdir -p "$DIAG"
cd "$ABL/combinel1"

export DEPLOYED_LOOM="${DEPLOYED:-[user-home]/t1/deployed/fullc2304/llm.fullc2304.loom}"
export BRIDGE_ROOT="${BRIDGE_ROOT:-$WORK/bridge}"
# diag workdirs are script-managed scratch: the diag program is regenerated
# on every run, so its provenance stamp is re-recorded, not preserved
rm -f "$DIAG"/s0/*/PROGRAM.sha256 "$DIAG"/s1/*/PROGRAM.sha256
PATCHED_LOOM="$PATCHED" python3 gen_comb_l1_diag.py "$DIAG" 0
PATCHED_LOOM="$PATCHED" python3 gen_comb_l1_diag.py "$DIAG" 1

echo "== compile diagnostic roots (gfx1201)"
mkdir -p "$DIAG/diag_base" "$DIAG/diag_l1" "$DIAG/diag_merge"
timeout 600 $LOOM "$DIAG/comb_l1_diag.loom" --target=amdgpu:gfx1201 \
    --format=amdgpu-hsaco --root=@g_ink_attn_combine_diag \
    --output=$DIAG/diag_base/kernel.hsaco
timeout 600 $LOOM "$DIAG/comb_l1_diag.loom" --target=amdgpu:gfx1201 \
    --format=amdgpu-hsaco --root=@g_ink_attn_combine_l1 \
    --output=$DIAG/diag_l1/kernel.hsaco
timeout 600 $LOOM "$DIAG/comb_l1_diag.loom" --target=amdgpu:gfx1201 \
    --format=amdgpu-hsaco --root=@g_ink_attn_combine_l1_merge_diag \
    --output=$DIAG/diag_merge/kernel.hsaco

for S in 0 1; do
  for K in diag_base diag_l1 diag_merge; do
    cp "$DIAG/$K/kernel.hsaco" "$DIAG/s$S/$K/kernel.hsaco"
  done
  for K in diag_base diag_l1 diag_merge; do
    echo "== run $K s$S"
    bash "$BRIDGE/run_bridge.sh" "$DIAG/s$S/$K" "$DIAG/s$S/$K/spec.json" "$TIMEOUT"
    if [ "$K" = "diag_l1" ]; then
      cp "$DIAG/s$S/diag_l1/cmb_a.raw" "$DIAG/s$S/diag_merge/cmb_a.raw"
      cp "$DIAG/s$S/diag_l1/cmb_ml.raw" "$DIAG/s$S/diag_merge/cmb_ml.raw"
    fi
    LOGDIR="$DIAG/logs_${K}_s$S"
    rm -rf "$LOGDIR" && mkdir -p "$LOGDIR"
    cp "$GUEST"/plugin-out/*.log "$LOGDIR"/ 2>/dev/null || true
  done
  echo "== f32 diff s$S"
  python3 "$ABL/combinel1/check_comb_l1_f32.py" "$DIAG/s$S" "$S"
done
echo "diag done"
