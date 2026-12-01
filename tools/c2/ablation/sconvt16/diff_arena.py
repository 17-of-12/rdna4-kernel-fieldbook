#!/usr/bin/env python3
"""Byte-exact arena comparison for the sconv t-in-[2,63] fused-vs-base runs.

Compares the final arena of the 5-launch base chain against the 2-launch
fused chain (and, in the t1 case, the deployed t==1 kernel) and reports a
per-region breakdown:

    f32 k ring  arena[0 .. 12288)
    f32 v ring  arena[12288 .. 24576)
    mid         arena[24576 .. 3833856)          (untouched by all paths)
    f16 k plane arena[3833856 .. +2129920)
    f16 v plane arena[3833856+2129920 .. +2129920)

Exit 0 = byte-identical, 1 = first difference reported, 2 = usage/IO.
"""
import json
import sys

LAYER_STRIDE = 79872
OFF_V = 12288
SWA_OFF = 3833856
PLANE_BYTES = 1040 * 2048
ARENA_BYTES = SWA_OFF + 2 * PLANE_BYTES

REGIONS = [
    ("f32 k ring", 0, 12288),
    ("f32 v ring", OFF_V, OFF_V + 12288),
    ("mid", OFF_V + 12288, SWA_OFF),
    ("f16 k plane", SWA_OFF, SWA_OFF + PLANE_BYTES),
    ("f16 v plane", SWA_OFF + PLANE_BYTES, SWA_OFF + 2 * PLANE_BYTES),
]


def compare(path_a, path_b, label):
    a = open(path_a, "rb").read()
    b = open(path_b, "rb").read()
    if len(a) != len(b):
        print(f"{label}: SIZE MISMATCH {len(a)} vs {len(b)}")
        return 1
    assert len(a) == ARENA_BYTES, f"arena size {len(a)} != {ARENA_BYTES}"
    diff = next((i for i in range(len(a)) if a[i] != b[i]), None)
    regions = []
    for name, lo, hi in REGIONS:
        d = next((i for i in range(lo, hi) if a[i] != b[i]), None)
        regions.append({"region": name, "bytes": hi - lo,
                        "identical": d is None,
                        "first_diff_off": d})
    result = {"label": label, "identical": diff is None,
              "first_diff_off": diff, "regions": regions}
    print(json.dumps(result, indent=2))
    if diff is not None:
        print(f"{label}: FIRST DIFF at byte {diff} "
              f"(base=0x{a[diff]:02x} fused=0x{b[diff]:02x})")
        return 1
    print(f"{label}: BYTE-IDENTICAL ({len(a)} bytes)")
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    return compare(sys.argv[1], sys.argv[2],
                   sys.argv[3] if len(sys.argv) > 3 else sys.argv[1] + " vs " + sys.argv[2])


if __name__ == "__main__":
    sys.exit(main())
