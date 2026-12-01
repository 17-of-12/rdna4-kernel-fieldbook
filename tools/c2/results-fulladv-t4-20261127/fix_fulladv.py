#!/usr/bin/env python3
"""Generate the fulladv check fixtures (fa_meta.npy, fa_orig.npy) on [gpu-host].

Layout is owned by build_fulladv.py (same constants); this file only writes
the numpy files the cases read via check.file.read.npy. Run from the staging
dir:  fix_fulladv.py <fixtures_dir>
"""
import os
import struct
import sys

T = 4
ROWS = 4
DEPTH = 124434
PAGES = (DEPTH + 15) // 16          # 7,778
BLOCKS = 12288   # map capacity per row = max blocks arg across cases (l1: 12,288)
POOL = 524288
POS_BYTES = 1024
PLANES = 16
RING = 174227456
PAGED = PLANES * POOL * POS_BYTES
META_I32 = 4 * 9 + 4
ORIG_I32 = ROWS * 10 + ROWS * BLOCKS


def i64(v):
    return struct.unpack("<ii", struct.pack("<q", v))


def main(outdir):
    try:
        import numpy as np
    except ImportError:
        raise SystemExit("numpy not available")
    os.makedirs(outdir, exist_ok=True)

    m = [0] * META_I32
    m[0] = ROWS
    for r in range(ROWS):
        b = 4 + r * 9
        m[b + 0] = 1    # length: one decode token per span
        m[b + 1] = DEPTH  # start position
        m[b + 2] = 0    # temperature bits (0.0f -> greedy)
        m[b + 3] = r    # row
        m[b + 4] = r    # first input slot
        m[b + 6] = 1    # flags: selected (bit 0), publish (bit 4 clear)
    arr = np.array(m, dtype=np.int32)
    np.save(f"{outdir}/fa_meta.npy", arr)
    # sanity: reload and check the layout invariants
    back = np.load(f"{outdir}/fa_meta.npy")
    assert back.dtype == np.int32 and back.shape == (META_I32,)
    assert back[0] == ROWS and back[4 + 0 * 9 + 1] == DEPTH

    o = [0] * ORIG_I32
    for r in range(ROWS):
        base = PAGED + r * RING
        rb = r * 10
        o[rb + 0], o[rb + 1] = i64(base)                 # read base
        o[rb + 2], o[rb + 3] = i64(base)                 # write base
        o[rb + 4], o[rb + 5] = 0, 0                      # unused
        o[rb + 6], o[rb + 7] = i64(999999999)            # fork (!= DEPTH)
        o[rb + 8], o[rb + 9] = i64(40 + r * BLOCKS * 4)  # map_origin
        mb = 40 + r * BLOCKS
        for p in range(BLOCKS):
            o[mb + p] = r * PAGES + p
    arr = np.array(o, dtype=np.int32)
    np.save(f"{outdir}/fa_orig.npy", arr)
    back = np.load(f"{outdir}/fa_orig.npy")
    assert back.shape == (ORIG_I32,)
    # worst-case arena offset: max plane (15) x max pool arg (65536, l1) +
    # max slot, times 1024 B, must stay inside the paged region
    maps = back[40:].reshape(ROWS, BLOCKS)
    max_slot = maps.max() * 16 + 15
    worst = (15 * 65536 + max_slot) * POS_BYTES
    assert worst < PAGED, worst
    print(f"fixtures ok: fa_meta {META_I32} i32, fa_orig {ORIG_I32} i32, "
          f"max physical {maps.max()}, worst arena offset {worst:,} < {PAGED:,}")


if __name__ == "__main__":
    main(sys.argv[1])
