#!/usr/bin/env bash
# E2 census: base vs variant g_ink_attention_flash2_partial_rdna4 on the
# Rocjitsu bridge, shapes t=256 and t=16 (identity self-prefill).
#
#   ./run_census.sh            # all four runs
#   T=256 ./run_census.sh      # one shape
#
# Per workdir ($QUAL/guest/work-e2-t<T>/{base,var}):
#   1. gen_partial_inputs.py writes the fixture (same bytes in both -
#      the census compares base vs variant on identical inputs)
#   2. loom-compile --root=@g_ink_attention_flash2_partial_rdna4
#      (production SDK 0.3.0; base from llm.fullc2304.loom, variant from
#      llm.e2lds.loom)
#   3. run_bridge.sh under the emulator with the SWA plugin config
#      (logging, throughput, instruction-mix, tick-span)
#
# Plugin logs are copied to <ablation>/e2lds/records/t<T>-{base,var}-logs/
# for extract_census.py. Outputs (out.raw) stay in the workdirs; the
# equivalence record (max abs/rel on out) lands in records/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
INK="$(cd "$HERE/../../../.." && pwd)"
LK=[project-home]/projects/lean-kernel
BRIDGE=$LK/scripts/rocjitsu-qual/loom-bridge
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOM=${LOOM:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
ROOT=g_ink_attention_flash2_partial_rdna4
RECORDS="$HERE/records"
mkdir -p "$RECORDS"

BASE_PROG=$INK/tmp/reproduce/fullc2304/llm.fullc2304.loom
VAR_PROG=$INK/tmp/reproduce/e2lds/llm.e2lds.loom
[ -f "$BASE_PROG" ] || { echo "missing $BASE_PROG" >&2; exit 1; }
[ -f "$VAR_PROG" ] || { echo "missing $VAR_PROG" >&2; exit 1; }

for T in ${T:-256 16}; do
  TIMEOUT=${TIMEOUT:-3600}
  SHAFILE="$RECORDS/t$T-inputs.sha"
  for V in base var; do
    PROG=$([ "$V" = base ] && echo "$BASE_PROG" || echo "$VAR_PROG")
    D="$QUAL/guest/work-e2-t$T/$V"
    LOGS="$RECORDS/t$T-$V-logs"
    echo "== t=$T $V"
    rm -rf "$D"; mkdir -p "$D"
    python3 "$HERE/gen_partial_inputs.py" "$D" "$T" \
      --spec spec.json --hsaco kernel.hsaco > "$D/manifest.json"
    (cd "$D" && sha256sum *.raw spec.json) > "$RECORDS/t$T-$V.inputs.sha"
    if [ "$V" = var ]; then
      cmp -s "$RECORDS/t$T-base.inputs.sha" "$RECORDS/t$T-var.inputs.sha" \
        || { echo "inputs diverged between base and var" >&2; exit 1; }
    fi
    rm -f "$SHAFILE"

    echo "  compile HSACO"
    timeout 1800 "$LOOM" "$PROG" --format=amdgpu-hsaco --target=amdgpu:gfx1201 \
      --root="@${ROOT}" --output="$D/kernel.hsaco"
    echo "    sha256 $(sha256sum "$D/kernel.hsaco" | cut -d' ' -f1 | cut -c1-16)..."

    echo "  run bridge (timeout $TIMEOUT)"
    bash "$BRIDGE/run_bridge.sh" "$D" "$D/spec.json" "$TIMEOUT" 2>&1 | sed 's/^/    /'

    rm -rf "$LOGS"; mkdir -p "$LOGS"
    cp "$QUAL/guest/plugin-out"/*.log "$LOGS"/
  done
  # rename for the input-identity check of the next shape iteration:
  # (base and var of the SAME shape are already compared above)
done

echo
echo "census extraction:"
python3 "$HERE/extract_census.py" --records "$RECORDS" --shapes ${T:-256 16}
