#!/usr/bin/env python3
"""run_eq.py - G1 bit-exactness comparison (card side).

Compares, bit-for-bit, the base-walk captures vs the candidate-walk
captures produced by eqmodule_base / eqmodule_cand:
  cap/h_000..h_151.npy   norm outputs at the 152 pair sites (2304 f32)
  cap/xq_000..xq_151.npy fused quant outputs at the 152 sites (4,608 B:
                         48 B scale+min + 2304 f32 codes + 48 B tail)
  cap/h_solo.npy         the 1 solo norm site
  cap/logits.npy         final logits (70,080 f32)
  cap/outputs.npy        final selected token (1 i32)

Pre-registered rule (rules.json g1): any single-bit difference fails.
Exit 0 only on all-pass.
"""
import sys

import numpy as np

N_PAIRS = 152


def cmp(a, b, what, exact_bits):
    # np.save wraps in a header; read via np.load for shape-safe compare
    fa, fb = np.load(a), np.load(b)
    if fa.shape != fb.shape:
        return f"{what}: SHAPE {fa.shape} vs {fb.shape}", False
    same = np.array_equal(fa.view(np.uint8), fb.view(np.uint8))
    if same:
        return None, True
    d = np.flatnonzero(fa.view(np.uint8).ravel() != fb.view(np.uint8).ravel())
    n = int(d.size)
    first = int(d[0])
    fa_flat = fa.view(np.uint8).ravel()
    fb_flat = fb.view(np.uint8).ravel()
    hexa = " ".join(f"{fa_flat[first+i]:02x}" for i in range(min(8, n)))
    hexb = " ".join(f"{fb_flat[first+i]:02x}" for i in range(min(8, n)))
    return (f"{what}: {n} byte diff(s), first at byte {first}: "
            f"base[{hexa}...] cand[{hexb}]"), False


def main(root):
    fails = []
    # per-pair h
    for k in range(N_PAIRS):
        msg, ok = cmp(f"{root}/cap_base/h_{k:03d}.npy",
                      f"{root}/cap_cand/h_{k:03d}.npy",
                      f"h_{k:03d} (pair {k})", True)
        if not ok:
            fails.append(msg)
    # per-pair xq
    for k in range(N_PAIRS):
        msg, ok = cmp(f"{root}/cap_base/xq_{k:03d}.npy",
                      f"{root}/cap_cand/xq_{k:03d}.npy",
                      f"xq_{k:03d} (pair {k})", True)
        if not ok:
            fails.append(msg)
    for name, what in (("h_solo.npy", "h_solo (solo norm)"),
                       ("logits.npy", "logits"),
                       ("outputs.npy", "outputs (selected token)")):
        msg, ok = cmp(f"{root}/cap_base/{name}", f"{root}/cap_cand/{name}", what, True)
        if not ok:
            fails.append(msg)
    if fails:
        print(f"G1 VERDICT: FAIL ({len(fails)} mismatch(es))")
        for f in fails[:20]:
            print(f"  {f}")
        sys.exit(1)
    print(f"G1 VERDICT: PASS - {N_PAIRS * 2 + 3} captures bit-exact "
          f"({N_PAIRS} pair h, {N_PAIRS} pair xq, h_solo, logits, outputs)")


if __name__ == "__main__":
    main(sys.argv[1])
