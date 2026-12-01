#!/usr/bin/env bash
# Offline compile gate for the SWA sconv fusion (card window 3, 2026-11-26).
#
# Compiles the chain kernels with the production SDK ([deploy-root]/venv03/bin,
# loom 0.3.0) at the card's exact target (amdgpu:gfx1201) and records, per
# kernel: HSACO size, sha256, VGPR, SGPR, spill count / spill store bytes
# (from loom-compile --compile-report=details).
#
#   A (deployed, 3037bff8...): ring_store, t1 (g_ink_sconv1), control
#                              (g_ink_attn_split_swa_span)
#   reduced (pinned, for stat/commit only - the deployed originals do not
#             compile standalone, TARGET/005; kernel bodies verbatim + one
#             t1-convention chan_off assume): stat, commit
#   B (fused, 97c2704d...):   fused A, fused B, ring_store, t1, control
#
# Fails closed if the control or the shared base kernels compile differently
# in A and B. Output: OUT_DIR/gate.json (+ per-kernel .hsaco/.report.json).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
INK=$(cd "$HERE/../../../.." && pwd)
LOOMC=${LOOMC:-[deploy-root]/venv03/bin/loom-compile}
OUT=${1:-$HERE/compile_gate}
mkdir -p "$OUT"

A=$INK/tmp/reproduce/guarded.loom
B=$INK/tmp/reproduce/sconvt16/llm.sconvtfuse.loom
RED=$HERE/llm.sconvt_base_reduced.loom

# stat/commit come from the pinned reduced program; regenerate so the
# gate is reproducible from the deployed tree.
python3 "$HERE/make_sconvt_reduced.py" >/dev/null

compile() { # tag prog root
  local tag=$1 prog=$2 root=$3
  local hs=$OUT/$tag.hsaco rep=$OUT/$tag.report.json
  if [ -f "$hs" ] && [ "$(sha256sum "$prog" | cut -d' ' -f1)" = "$(cat $hs.src 2>/dev/null)" ]; then
    echo "cached $tag"
    return
  fi
  "$LOOMC" "$prog" --target=amdgpu:gfx1201 --format=amdgpu-hsaco \
    --root=@$root --output="$hs" \
    --compile-report=details --compile-report-output="$rep" >/dev/null
  sha256sum "$prog" | cut -d' ' -f1 > "$hs.src"
  echo "compiled $tag ($(stat -c%s "$hs") B)"
}

compile base_stat      "$RED" g_ink_sconv_stat_c1024
compile base_commit    "$RED" g_ink_sconv_commit_c1024
compile base_ringstore "$A"   g_ink_kv_prep_store_swa_ring
compile base_t1        "$A"   g_ink_sconv1_swa_kv_prep_store
compile base_control   "$A"   g_ink_attn_split_swa_span
compile fused_A        "$B"   g_ink_sconvt_swa_kv_prep_store
compile fused_B        "$B"   g_ink_sconv_commit_kv_c1024
compile fused_ringstore "$B"  g_ink_kv_prep_store_swa_ring
compile fused_t1        "$B"  g_ink_sconv1_swa_kv_prep_store
compile fused_control   "$B"  g_ink_attn_split_swa_span

python3 - "$OUT" <<'EOF'
import hashlib, json, os, sys
out = sys.argv[1]

def load(tag):
    rep = json.load(open(os.path.join(out, tag + ".report.json")))
    hs = open(os.path.join(out, tag + ".hsaco"), "rb").read()
    res = {k["name"]: k for k in rep["residency_constraints"]["rows"]}
    row = rep["entries"]["rows"][0]
    alloc = row.get("allocation", {})
    get = lambda k: row.get("allocation_" + k, alloc.get(k))
    return {
        "size": len(hs),
        "sha256": hashlib.sha256(hs).hexdigest(),
        "vgpr": res.get("amdgpu.vgpr", {}).get("units"),
        "sgpr": res.get("amdgpu.sgpr", {}).get("units"),
        "lds": res.get("amdgpu.lds", {}).get("units"),
        "spill_count": get("spill_count"),
        "spill_store_bytes": get("materialized_spill_store_bytes"),
        "spill_storage_bytes": get("materialized_spill_storage_bytes"),
    }

kernels = {}
for tag in ("base_stat", "base_commit", "base_ringstore", "base_t1",
            "base_control", "fused_A", "fused_B", "fused_ringstore",
            "fused_t1", "fused_control"):
    kernels[tag] = load(tag)

# fail-closed: A and B must compile the shared kernels byte-identically
for shared in ("ringstore", "t1", "control"):
    a, b = kernels[f"base_{shared}"], kernels[f"fused_{shared}"]
    if a["sha256"] != b["sha256"]:
        raise SystemExit(f"FAIL: {shared} HSACO differs between A and B "
                         f"({a['sha256'][:12]} vs {b['sha256'][:12]})")

gate = {"kernels": kernels,
        "control_identical_ab": True,
        "shared_identical_ab": ["ringstore", "t1", "control"]}
json.dump(gate, open(os.path.join(out, "gate.json"), "w"), indent=1)

print(f"{'kernel':22s} {'size':>6s} {'vgpr':>5s} {'sgpr':>5s} {'spills':>7s}  sha256")
for tag, k in kernels.items():
    print(f"{tag:22s} {k['size']:6d} {k['vgpr']:5d} {k['sgpr']:5d} "
          f"{k['spill_count']:7d}  {k['sha256'][:16]}...")

base = [kernels["base_stat"], kernels["base_commit"], kernels["base_ringstore"]]
bmax = {r: max(k[r] or 0 for k in base)
        for r in ("vgpr", "sgpr", "spill_count", "spill_store_bytes")}
print("\nbase chain max (stat, commit, ring_store):", bmax)
ok = True
for tag in ("fused_A", "fused_B"):
    k = kernels[tag]
    within = all((k[r] or 0) <= bmax[r] for r in bmax)
    ok &= within
    print(f"{tag}: within base chain resource envelope: {within}")
print("gate:", "PASS" if ok else "NOTE: fused kernel exceeds base envelope "
      "(see report)")
EOF
