#!/usr/bin/env python3
"""fix_fa_orig.py - repair the record/map layout collision in fa_orig.npy.

Root cause (2026-11-27 span_l1 post-mortem): the generator wrote the four
per-row page maps starting at byte 40 (right after the FIRST record), while
the kernel's record convention (g_gdn_slots / g_kv_offset8) places record r
at byte 40*r. So:

  - map0's first 30 i32 slots overlap records 1-3: the kernel reads record
    bytes as physical indices (174227456, 999999999, ...) -> K/V offsets of
    2.6-5.7 TiB into the 9.29 GiB arena -> GCVM page fault (or a hang when
    the far VA happens to be mapped).
  - rows 1-3 resolve their maps to regions whose entries run past
    [0, blocks) as well.

The repair keeps every record field the kernel reads byte-identical (the
swa path's ring pointers read/write and the fork sentinel), re-points each
record's map_ptr at the correct table slot, and places the four identity
maps at 160 + r*49152. The identity data is the file's OWN valid block
(byte 160, verified 12288/12288) - nothing fabricated.

4 records (4 x 40 B = 160) + 4 maps (4 x 49152 B) = 196,768 B = exactly the
declared tensor<49192xi32>.

usage: fix_fa_orig.py <in.npy> <out.npy> [<meta.npy>]
Refuses to run unless (a) the input has the broken layout it expects,
(b) the identity block verifies, and (c) the output passes
fixture_preflight (imported from this directory). The meta fixture for the
self-check defaults to the <in.npy> directory's fa_meta.npy.
"""
import array
import math
import struct
import subprocess
import sys


def npy_load(path):
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            sys.exit("fix_fa_orig: not an .npy file")
        ver = f.read(2)
        hl = struct.unpack("<H" if ver == b"\x01\x00" else "<I",
                           f.read(2 if ver == b"\x01\x00" else 4))[0]
        f.read(hl)
        data = f.read()
    a = array.array("i")
    a.frombytes(data)
    return a


def npy_save(path, a):
    d = a.tobytes()
    hdr = ("{'descr': '<i4', 'fortran_order': False, 'shape': (%d,)}\n"
           % len(a)).encode()
    pad = (64 - (len(hdr) + 10) % 64) % 64
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY" + b"\x01\x00" + struct.pack("<H", len(hdr) + pad)
                + hdr + b" " * pad + d)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: fix_fa_orig.py <in.npy> <out.npy> [<meta.npy>]")
    src, dst = sys.argv[1], sys.argv[2]
    import os
    meta = sys.argv[3] if len(sys.argv) > 3 else \
        os.path.join(os.path.dirname(os.path.abspath(src)), "fa_meta.npy")
    a = npy_load(src)
    N = len(a)
    if N != 49192:
        sys.exit(f"fix_fa_orig: expected 49192 i32 (196768 B), got {N}")

    blocks = 12288
    arena = 9286844416
    fork_sentinel = 999999999

    # 1. records: preserve all fields, verify the swa path's invariants.
    recs = []
    for r in range(4):
        read, write, pad, fork, map_ptr = struct.unpack(
            "<5q", struct.pack("<10i", *a[r * 10: r * 10 + 10]))
        if fork != fork_sentinel:
            sys.exit(f"fix_fa_orig: record {r} fork={fork} != sentinel {fork_sentinel}; "
                     f"input is not the layout this fixer expects")
        if not (0 < read < arena and 0 < write < arena):
            sys.exit(f"fix_fa_orig: record {r} ring pointers read=0x{read:x} "
                     f"write=0x{write:x} outside the arena; refusing to touch it")
        recs.append((read, write, pad, fork, map_ptr))

    # 2. the file's own valid identity block, at byte 160 (i32 40).
    ident = a[40: 40 + blocks]
    if not all(ident[i] == i for i in range(blocks)):
        sys.exit("fix_fa_orig: the identity block at byte 160 is not "
                 f"12288/12288 identity; refusing to fabricate map data")

    # 3. prove the input is actually broken (fixing an already-valid file
    #    would silently change campaign data).
    broken = False
    for r in range(4):
        mp = recs[r][4]
        if not (0 <= mp < 196768) or mp + 4 * blocks > 196768:
            broken = True
            break
        m = a[mp // 4: mp // 4 + blocks]
        if any(not (0 <= x < blocks) for x in m):
            broken = True
            break
    if not broken:
        sys.exit("fix_fa_orig: input already satisfies the contract; nothing to fix "
                 "(refusing to touch valid campaign data)")

    # 4. rebuild: [rec0..rec3][map0..map3], map_r at byte 160 + r*49152.
    #    (map_ptr is a BYTE offset: the kernel views %origins at that offset.)
    out = array.array("i")
    MAP0 = 160  # first map at byte 160 (i32 index 40)
    for r in range(4):
        read, write, pad, fork, _old = recs[r]
        out.extend(struct.unpack("<10i", struct.pack("<5q", read, write, pad,
                                                     fork, MAP0 + r * 4 * blocks)))
    for r in range(4):
        out.extend(ident)
    assert len(out) == 49192
    npy_save(dst, out)

    # 5. self-verify with the class gate.
    p = subprocess.run(
        [sys.executable,
         "fixture_preflight.py",
         "--origins", dst, "--meta", meta,
         "--blocks", str(blocks), "--pool", "65536", "--planes", "16",
         "--arena-bytes", str(arena)],
        capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"fix_fa_orig: output FAILED fixture_preflight:\n{p.stdout}\n{p.stderr}")
    print(f"fix_fa_orig: {dst} repaired and verified "
          f"(records preserved, map_ptr -> byte {MAP0} + r*{4 * blocks}, "
          f"4 x identity maps, {len(out)} i32)")


if __name__ == "__main__":
    main()
