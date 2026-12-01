#!/usr/bin/env python3
"""Byte-exact arena comparison for the Fusion-A (FULL 5->2) bridge runs.

Compares the final arena of the 4-launch base chain (dyn_k -> dyn_v ->
kv_prep_store -> commit_kv) against the 2-launch fused chain
(g_ink_sconvt_dyn_kv_prep_store -> commit_kv) - and, in the t==1 case,
against the deployed t1 twin chain - with a per-region breakdown:

    fp8 k plane  arena[fslot*2*POOL_BYTES .. +POOL_BYTES)
    fp8 v plane  arena[(fslot*2+1)*POOL_BYTES .. +POOL_BYTES)
    f32 k ring   arena[RING_BASE + slot*79872 .. +12288)
    f32 v ring   arena[RING_BASE + slot*79872 + 12288 .. +12288)
    (all other bytes must remain the 0x5A sentinel on both sides)

usage: diff_arena.py <arena_a> <arena_b> <slot> <fslot> [label]
Exit 0 = byte-identical, 1 = first difference reported, 2 = usage/IO.
"""
import json
import sys

LAYER_STRIDE = 79872
RING_BYTES = 3 * 1024 * 4
OFF_V = 12288
POOL_BYTES = 512 * 1024
RING_BASE = 6 * 1024 * 1024
ARENA_BYTES = 8 * 1024 * 1024


def regions(slot, fslot):
    klo = fslot * 2 * POOL_BYTES
    vlo = (fslot * 2 + 1) * POOL_BYTES
    rbase = RING_BASE + slot * LAYER_STRIDE
    return [
        ("fp8 k plane", klo, klo + POOL_BYTES),
        ("fp8 v plane", vlo, vlo + POOL_BYTES),
        ("f32 k ring", rbase, rbase + RING_BYTES),
        ("f32 v ring", rbase + OFF_V, rbase + OFF_V + RING_BYTES),
    ]


def compare(path_a, path_b, slot, fslot, label):
    a = open(path_a, "rb").read()
    b = open(path_b, "rb").read()
    if len(a) != len(b):
        print(f"{label}: SIZE MISMATCH {len(a)} vs {len(b)}")
        return 1
    if len(a) != ARENA_BYTES:
        print(f"{label}: arena size {len(a)} != {ARENA_BYTES}")
        return 1
    diff = next((i for i in range(len(a)) if a[i] != b[i]), None)
    out_regions = []
    for name, lo, hi in regions(slot, fslot):
        d = next((i for i in range(lo, hi) if a[i] != b[i]), None)
        out_regions.append({"region": name, "bytes": hi - lo,
                            "identical": d is None, "first_diff_off": d})
    lo_end = RING_BASE + slot * LAYER_STRIDE + OFF_V + RING_BYTES
    outside = [i for i in range(len(a)) if a[i] != b[i]
               if not any(lo <= i < hi for _, lo, hi in regions(slot, fslot))]
    result = {"label": label, "identical": diff is None,
              "first_diff_off": diff, "regions": out_regions,
              "diffs_outside_regions": len(outside)}
    print(json.dumps(result, indent=2))
    if diff is not None:
        print(f"{label}: FIRST DIFF at byte {diff} "
              f"(a=0x{a[diff]:02x} b=0x{b[diff]:02x})")
        return 1
    print(f"{label}: BYTE-IDENTICAL ({len(a)} bytes)")
    return 0


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    a, b, slot, fslot = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    label = sys.argv[5] if len(sys.argv) > 5 else f"{a} vs {b}"
    return compare(a, b, slot, fslot, label)


if __name__ == "__main__":
    sys.exit(main())
