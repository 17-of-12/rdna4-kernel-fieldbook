#!/usr/bin/env python3
"""hostdiff.py — on-card A-vs-B byte diff for fuse-win-20261127.

Compares the per-chain arena/x dumps that the card runs produced:

  FFA (Fusion A, FULL c1024 tail), per run i in 1..3:
    A-vs-B (same run b{i}):  ffa_fuse_{v} *_fuse  vs  ffa_base_{v} *_base
    base control (a{i} vs b{i}): ffa base dumps across programs
  FFB (Fusion B, c2304 tail), per run i in 1..3:
    A-vs-B (same run c{i}):  ffb_fuse_{v} {x,arena}_fuse  vs  ffb_base_{v} {x,arena}_base
    base control (a{i} vs c{i}): ffb base dumps across programs

The dumps were copied into the run dir by run_fuse.sh's copy_dumps step
(case-prefixed), because loom-benchmark writes check.file.write.npy output
to its own /tmp/iree-loom-benchmark/<module-hash> dir, not the run dir.

Exit 0 iff every comparison is byte-identical. Any difference is a FAILED
window: the fused kernel is not equivalent on the card (stop and report,
do not analyze timings).
"""
import os
import sys

import numpy as np


def load(p):
    return np.fromfile(p, dtype=np.int8)


def main():
    res = os.path.abspath(sys.argv[1])
    ok = True

    def cmp_pair(label, pa, pb, dt=np.int8):
        """Byte-identity. The files are .npy (128-B header + payload): the
        header carries dtype/shape, so any size/shape difference shows up in
        the byte compare. No absolute-size assertion: the arena x buffer is
        fp8-quantized (2304 B/token), not f32, so the payload size is a
        property of the arena layout, not of this diff."""
        nonlocal ok
        if not os.path.exists(pa) or not os.path.exists(pb):
            print(f"MISSING  {label}: pa={os.path.basename(pa) if os.path.exists(pa) else pa} "
                  f"pb={os.path.basename(pb) if os.path.exists(pb) else pb}")
            ok = False
            return
        a = np.fromfile(pa, dtype=dt)
        b = np.fromfile(pb, dtype=dt)
        if a.size != b.size:
            print(f"DIFFER   {label}: size {a.size} != {b.size}")
            ok = False
            return
        n = int((a != b).sum())
        if n:
            idx = np.nonzero(a != b)[0][:8]
            print(f"DIFFER   {label}: {n}/{a.size} bytes")
            for i in idx:
                print(f"    offset {i}: A={a[i]} B={b[i]}")
            ok = False
        else:
            print(f"IDENTICAL  {label}  ({a.size} B)")

    for i in (1, 2, 3):
        ra, rb, rc = f"{res}/a{i}", f"{res}/b{i}", f"{res}/c{i}"
        # ---- FFA: arena dumps (raw bytes incl. 128-B npy header)
        for v in ("fresh", "pop"):
            cmp_pair(f"b{i} FFA {v} fused-vs-base",
                     f"{rb}/ffa_fuse_{v}_fuseactual_ffa_{v}_fuse.npy",
                     f"{rb}/ffa_base_{v}_fuseactual_ffa_{v}_base.npy")
            cmp_pair(f"a{i}vsb{i} FFA {v} base-control",
                     f"{ra}/ffa_base_{v}_fuseactual_ffa_{v}_base.npy",
                     f"{rb}/ffa_base_{v}_fuseactual_ffa_{v}_base.npy")
        # ---- FFB: x dumps + arena dumps (raw bytes incl. header)
        for v in ("t4p", "t16p", "t16f"):
            cmp_pair(f"c{i} FFB {v} x fused-vs-base",
                     f"{rc}/ffb_fuse_{v}_fuseactual_ffb_{v}_x_fuse.npy",
                     f"{rc}/ffb_base_{v}_fuseactual_ffb_{v}_x_base.npy")
            cmp_pair(f"c{i} FFB {v} arena fused-vs-base",
                     f"{rc}/ffb_fuse_{v}_fuseactual_ffb_{v}_arena_fuse.npy",
                     f"{rc}/ffb_base_{v}_fuseactual_ffb_{v}_arena_base.npy")
            cmp_pair(f"a{i}vsc{i} FFB {v} x base-control",
                     f"{ra}/ffb_base_{v}_fuseactual_ffb_{v}_x_base.npy",
                     f"{rc}/ffb_base_{v}_fuseactual_ffb_{v}_x_base.npy")
            cmp_pair(f"a{i}vsc{i} FFB {v} arena base-control",
                     f"{ra}/ffb_base_{v}_fuseactual_ffb_{v}_arena_base.npy",
                     f"{rc}/ffb_base_{v}_fuseactual_ffb_{v}_arena_base.npy")

    print()
    print("HOSTDIFF: " + ("ALL IDENTICAL" if ok else "FAILURES PRESENT - window is NOT equivalent on the card"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
