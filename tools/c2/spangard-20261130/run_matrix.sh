#!/usr/bin/env bash
# SpanGuard matrix: build the HSACOs, generate the input matrix, run every
# workdir under the rocjitsu bridge, and gate the outputs against the f64
# oracle.
#
#   bash run_matrix.sh [outroot]
#
# outroot defaults to [user-home]/spanguard/matrix-<date>. Steps:
#   1. compile guard.hsaco  (guard_kernel.loom, root @g_spanguard_decision)
#   2. compile span.hsaco   (the live program, roots @g_ink_attn_split_span
#      + @g_ink_attn_split_span_l1; multi-root HSACO)
#   3. gen_matrix.py        (shared inputs + per-run workdirs + runs.txt)
#   4. run every line of runs.txt through loom-bridge/run_bridge.sh
#   5. oracle.py            (the gate; exit 0 = PASS)
#
# Exit status: the oracle's (0 PASS / 1 FAIL); 2 = build or run error.
set -u

INK=[project-home]/projects/inkling
LEAN=[project-home]/projects/lean-kernel
BR=$INK/tools/c2/spangard-20261130
QUAL=${QUAL:-[user-home]/rocjitsu-[ci-host]}
LOOMC=${LOOMC:-[user-home]/loom-0.3.0/.venv/bin/loom-compile}
LIVE=$INK/tmp/reproduce/live/llm.loom
OUT=${1:-[user-home]/spanguard/matrix-$(date +%Y%m%d)}
HS=$BR/hsaco
TIMEOUT=${TIMEOUT:-3600}

# Fail closed on the wrong live program (the kernels are hash-pinned to it).
LIVE_HASH=$(sha256sum "$LIVE" | cut -d' ' -f1)
PINNED_LIVE=113c95b7adade76d30b68366caa995cc6cb3f1c80c0caeb0553ffc9cc4238224
[ "$LIVE_HASH" = "$PINNED_LIVE" ] || {
  echo "live program hash $LIVE_HASH != pinned $PINNED_LIVE" >&2; exit 2; }

mkdir -p "$HS" "$OUT"

compile() { # prog outname root1 [root2 ...]
  local prog=$1 out=$2; shift 2
  local roots=("$@")
  local h
  h=$(sha256sum "$prog" | cut -d' ' -f1)
  for r in "${roots[@]}"; do h="$h $r"; done
  if [ -f "$HS/$out" ] && [ "$(cat "$HS/$out.src" 2>/dev/null)" = "$h" ]; then
    echo "hsaco: cached $out"
    return 0
  fi
  echo "hsaco: compiling $out (roots: ${roots[*]})"
  local rootflags=()
  for r in "${roots[@]}"; do rootflags+=(--root=@"$r"); done
  "$LOOMC" "$prog" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    "${rootflags[@]}" --output="$HS/$out" || return 1
  echo "$h" > "$HS/$out.src"
  echo "hsaco: ok $out ($(stat -c%s "$HS/$out") B)"
}

compile "$BR/guard_kernel.loom" guard.hsaco g_spanguard_decision || exit 2
compile "$LIVE" span.hsaco g_ink_attn_split_span \
  g_ink_attn_split_span_l1 || exit 2

python3 "$BR/gen_matrix.py" "$OUT" --hsaco-dir "$HS" || exit 2

rc=0
while IFS=$'\t' read -r label wdir; do
  [ -z "${label:-}" ] && continue
  echo "=== $label ==="
  QUAL=$QUAL bash "$LEAN/scripts/rocjitsu-qual/loom-bridge/run_bridge.sh" \
    "$wdir" "$wdir/spec.json" "$TIMEOUT" \
    || { echo "RUN FAILED: $label" >&2; rc=1; continue; }
done < "$OUT/runs.txt"
[ $rc -ne 0 ] && { echo "run_matrix: bridge runs failed (rc=$rc)" >&2; exit 2; }

python3 "$BR/oracle.py" "$OUT" "$OUT/manifest.json"
