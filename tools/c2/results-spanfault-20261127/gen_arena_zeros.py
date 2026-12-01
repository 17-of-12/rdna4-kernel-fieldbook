#!/usr/bin/env python3
"""gen_arena_zeros.py - write the 9,286,844,416 B zero .npy fixture.

For make_fileread.py (Falsifier B). A .npy v1.0 file: 6-byte magic
\\x93NUMPY, version '1.0', a header dict {'descr': '|u1', 'fortran_order':
False, 'shape': (9286844416,)} padded with spaces to a 64-byte boundary
(header length field = 2 bytes little-endian). Plain file writing; no
card access. ~9.28 GB of zeros -> verify sha256 of the zero run is all
zero bytes by construction (the header is the only non-zero prefix).

usage: gen_arena_zeros.py <outdir>
out:   <outdir>/fixtures/arena_zeros.npy
"""
import os
import struct
import sys

N = 9286844416


def main(outdir):
    fdir = os.path.join(outdir, "fixtures")
    os.makedirs(fdir, exist_ok=True)
    dst = os.path.join(fdir, "arena_zeros.npy")
    hdr = b"{'descr': '|i1', 'fortran_order': False, 'shape': (9286844416,)}"
    # header payload = magic + version + len(2 LE) + header + one trailing space
    payload = hdr + b" "
    pad = (64 - (len(payload) + 10) % 64) % 64
    payload = payload + b" " * pad
    with open(dst, "wb") as fh:
        fh.write(b"\x93NUMPY")
        fh.write(b"\x01\x00")
        fh.write(struct.pack("<H", len(payload)))
        fh.write(payload)
        # zero body in 64 MiB chunks
        chunk = b"\x00" * (64 << 20)
        remaining = N
        while remaining > 0:
            fh.write(chunk[:remaining])
            remaining -= 64 << 20
    size = os.path.getsize(dst)
    expected = 10 + len(payload) + N
    if size != expected:
        raise SystemExit(f"SIZE_MISMATCH: {size} != {expected}")
    print(f"[gen_arena_zeros] {dst} {size} B (header {10 + len(payload)} B + {N} zeros)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
