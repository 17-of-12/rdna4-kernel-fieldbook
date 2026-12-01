#!/usr/bin/env bash
# T1 level-1 combine: compile the three kernels, generate the bridge
# fixtures/specs, run the base dispatch and the l1+merge chain on the
# rocjitsu emulator for both s_eff shapes, and extract per-dispatch
# counters (wave instructions, instruction families, ticks).
#
#   bash run_comb_l1_bridge.sh            # WORK=[user-home]/t1/combl1/bridge
#
# Outputs under $WORK:
#   base/kernel.hsaco  l1/kernel.hsaco  merge/kernel.hsaco
#   s<0|1>/{base,l1,merge}/  fixtures + spec.json + outputs
#   logs_{base,l1,merge}_s<0|1>/  plugin logs (logging/throughput/
#                                 instruction-mix/tick-span)
#   counters.json  per-dispatch counter records (extract_counters.py)
#   chain.json     chain-level census (dispatches, wave + global instrs)
set -euo pipefail
ABL=[project-home]/projects/inkling/tools/c2/ablation
BRIDGE=[project-home]/projects/lean-kernel/scripts/rocjitsu-qual/loom-bridge
LOOM=[user-home]/loom-0.3.0/.venv/bin/loom-compile
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
GUEST=$QUAL/guest
DEPLOYED=${DEPLOYED:-[user-home]/t1/deployed/fullc2304/llm.fullc2304.loom}
WORK=${WORK:-[user-home]/t1/combl1/bridge}
PATCHED=${PATCHED:-$(dirname "$WORK")/llm.comb_l1.loom}
TIMEOUT=${TIMEOUT:-600}
mkdir -p "$WORK" "$WORK/base" "$WORK/l1" "$WORK/merge"
cd "$ABL/combinel1"

echo "== compile (gfx1201, standalone)"
timeout 600 $LOOM "$DEPLOYED" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@g_ink_attn_combine --output=$WORK/base/kernel.hsaco
timeout 600 $LOOM "$PATCHED" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@g_ink_attn_combine_l1 --output=$WORK/l1/kernel.hsaco
timeout 600 $LOOM "$PATCHED" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@g_ink_attn_combine_l1_merge --output=$WORK/merge/kernel.hsaco

export DEPLOYED_LOOM="$DEPLOYED" PATCHED_LOOM="$PATCHED"
for S in 0 1; do
  echo "== fixtures s$S"
  python3 gen_comb_l1_bridge.py "$WORK" "$S"
  for K in base l1 merge; do
    cp "$WORK/$K/kernel.hsaco" "$WORK/s$S/$K/kernel.hsaco"
  done
  for K in base l1 merge; do
    echo "== run $K s$S"
    bash "$BRIDGE/run_bridge.sh" "$WORK/s$S/$K" "$WORK/s$S/$K/spec.json" "$TIMEOUT"
    if [ "$K" = "l1" ]; then
      # the merge dispatch consumes the partials the l1 dispatch just wrote
      cp "$WORK/s$S/l1/cmb_a.raw" "$WORK/s$S/merge/cmb_a.raw"
      cp "$WORK/s$S/l1/cmb_ml.raw" "$WORK/s$S/merge/cmb_ml.raw"
    fi
    LOGDIR="$WORK/logs_${K}_s$S"
    rm -rf "$LOGDIR" && mkdir -p "$LOGDIR"
    cp "$GUEST"/plugin-out/*.log "$LOGDIR"/ 2>/dev/null || true
    for f in logging throughput instruction-mix tick-span; do
      [ -s "$LOGDIR/$f.log" ] || { echo "missing plugin log $f.log ($K s$S)" >&2; exit 1; }
    done
    echo "  counters:"
    ( cd "$BRIDGE" && python3 extract_counters.py "$LOGDIR" \
        "$(python3 -c "import json;print(json.load(open('$WORK/s$S/$K/spec.json'))['kernel'])")" \
      | tee "$LOGDIR/counters.json" )
  done
done

echo "== shipped-bytes equivalence (c25_cmb class)"
for S in 0 1; do
  python3 check_comb_l1_eq.py "$WORK/s$S/base/out.raw" \
      "$WORK/s$S/merge/out_l1.raw" --out "$WORK/eq_s$S.json" \
    || { echo "EQ GATE FAILED s$S" >&2; exit 1; }
done

echo "== chain census"
python3 - "$WORK" <<'EOF'
import json, sys, os
work = sys.argv[1]
chain = {}
for s in ("0", "1"):
    row = {"dispatches": {}, "wave_instructions": {}, "global_instructions": {},
           "ticks": {}}
    for k in ("base", "l1", "merge"):
        c = json.load(open(os.path.join(work, f"logs_{k}_s{s}", "counters.json")))
        name = c["kernel"]
        row["dispatches"][name] = 1
        row["wave_instructions"][name] = c["wave_instructions"]
        row["global_instructions"][name] = c["families"].get("global")
        row["ticks"][name] = c["wall_seconds_host_sim"]
    # chain totals: base is a single dispatch; the l1 chain is two
    row["chain_wave_instructions"] = {
        "base": row["wave_instructions"]["g_ink_attn_combine"],
        "l1": row["wave_instructions"]["g_ink_attn_combine_l1"]
              + row["wave_instructions"]["g_ink_attn_combine_l1_merge"],
    }
    row["chain_global_instructions"] = {
        "base": row["global_instructions"]["g_ink_attn_combine"],
        "l1": row["global_instructions"]["g_ink_attn_combine_l1"]
              + row["global_instructions"]["g_ink_attn_combine_l1_merge"],
    }
    row["chain_dispatches"] = {"base": 1, "l1": 2}
    chain[f"s_eff={'256' if s == '0' else '128'}"] = row
chain["note"] = ("host-sim wall_seconds and ticks are host wall time of the "
                 "emulator, NOT GPU time - census only (docs/19 s4)")
json.dump(chain, open(os.path.join(work, "chain.json"), "w"), indent=2)
print(json.dumps(chain, indent=2))
EOF
