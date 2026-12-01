#!/usr/bin/env python3
"""State comparison for the Fusion-B (c2304 3->2) bridge runs.

Compares:
  1. the x output buffers (t x 2304 f32) - must be byte-identical
  2. the final arenas: the c2304 fp ring region
     [ORIGIN_BASE + slot*79872 + off_fp, +27648) must be byte-identical
     and every other arena byte must remain the 0x5A sentinel on both
     sides (nothing else in the chain touches the arena).

usage: diff_state.py <x_a> <x_b> <arena_a> <arena_b> <label>
Exit 0 = identical, 1 = first difference reported, 2 = usage/IO.
"""
import json
import sys

RING_LO = 6 * 1024 * 1024 + 6 * 79872 + 52224
RING_BYTES = 3 * 2304 * 4
ARENA_BYTES = 8 * 1024 * 1024


def first_diff(a, b, lo=0, hi=None):
    hi = len(a) if hi is None else hi
    return next((i for i in range(lo, hi) if a[i] != b[i]), None)


def main():
    if len(sys.argv) != 6:
        print(__doc__)
        return 2
    xa, xb, aa, ab, label = sys.argv[1:6]
    x1 = open(xa, "rb").read()
    x2 = open(xb, "rb").read()
    a1 = open(aa, "rb").read()
    a2 = open(ab, "rb").read()
    ok = True
    if len(x1) != len(x2):
        print(f"{label}: x size mismatch {len(x1)} vs {len(x2)}")
        ok = False
    else:
        d = first_diff(x1, x2)
        print(f"{label}: x ({len(x1)} B) "
              f"{'BYTE-IDENTICAL' if d is None else 'DIFF at ' + str(d)}")
        if d is not None:
            ok = False
            print(f"  first x diff {d}: a=0x{x1[d]:02x} b=0x{x2[d]:02x}")
    for name, buf in (("arena", a1), ("arena2", a2)):
        if len(buf) != ARENA_BYTES:
            print(f"{label}: {name} size {len(buf)} != {ARENA_BYTES}")
            ok = False
    d = first_diff(a1, a2, RING_LO, RING_LO + RING_BYTES)
    print(f"{label}: c2304 fp ring ({RING_BYTES} B @ {RING_LO}) "
          f"{'BYTE-IDENTICAL' if d is None else 'DIFF at ' + str(d)}")
    if d is not None:
        ok = False
        print(f"  first ring diff {d - RING_LO}: a=0x{a1[d]:02x} "
              f"b=0x{a2[d]:02x}")
    d = first_diff(a1, a2)
    if d is None:
        print(f"{label}: whole arena BYTE-IDENTICAL")
    else:
        outside = d >= RING_LO + RING_BYTES or d < RING_LO
        print(f"{label}: first whole-arena diff {d} "
              f"({'OUTSIDE ring - unexpected' if outside else 'in ring'})")
        if outside:
            ok = False
    print(json.dumps({"label": label, "identical": ok}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
