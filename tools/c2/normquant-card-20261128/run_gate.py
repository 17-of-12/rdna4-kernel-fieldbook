#!/usr/bin/env python3
"""run_gate.py - the pre-registered 8-pair equivalence gate (card side).

For each of the 8 sample (block, plane) pairs, the base pair
(g_ink_rms_norm_plane -> g_quant_q8) and the fused kernel
(g_ink_rms_norm_q8) ran on the SAME card-captured x-row (2304 f32, as it
exists at the pair site) and the SAME package norm weight (2304 f32).
Rules (rules.json equivalence_gate, pre-registered):
  out_bytes_flips_allowed    = 0   (the 2304 f32 h bytes)
  xq_code_bytes_flips_allowed= 0   (the quant code bytes)
  xq_meta_bytes_flips_allowed= 0   (scale + min + tail meta bytes)
Any single-byte difference -> exit 1 (STOP: no timing, no deploy).

The 4608 B xq capture is compared as raw bytes (codes and meta together,
0 flips on both - stricter than the two-field split, same rule).

The 8 sample (block, plane) pair indices come from gate_samples.json
(staged, fixed before any card run): [0, 1, 11, 12, 43, 44, 80, 144].
"""
import json
import sys

import numpy as np


def cmp(a, b, what):
    fa, fb = np.load(a), np.load(b)
    if fa.shape != fb.shape:
        return f"{what}: SHAPE {fa.shape} vs {fb.shape}"
    da, db = fa.view(np.uint8).ravel(), fb.view(np.uint8).ravel()
    d = np.flatnonzero(da != db)
    if d.size == 0:
        return None
    first = int(d[0])
    hexa = " ".join(f"{da[first+i]:02x}" for i in range(min(8, d.size)))
    hexb = " ".join(f"{db[first+i]:02x}" for i in range(min(8, d.size)))
    return (f"{what}: {d.size} byte flip(s), first at byte {first}: "
            f"base[{hexa}...] cand[{hexb}]")


def main(root):
    with open(f"{root}/gate_samples.json") as fh:
        pairs = [s["pair"] for s in json.load(fh)["sites"]]
    assert len(pairs) == 8, pairs
    fails = []
    for k in pairs:
        for f, what in (("g_{:03d}_h.npy", f"pair {k} out (h)"),
                        ("g_{:03d}_xq.npy", f"pair {k} xq (codes+meta)")):
            msg = cmp(f"{root}/gate_base/{f.format(k)}",
                      f"{root}/gate_cand/{f.format(k)}", what)
            if msg:
                fails.append(msg)
    if fails:
        print(f"GATE VERDICT: FAIL ({len(fails)} mismatch(es))")
        for f in fails:
            print(f"  {f}")
        sys.exit(1)
    print("GATE VERDICT: PASS - 8 pairs x (out 9216 B + xq 4608 B) bit-exact, "
          "0 differing bytes")


if __name__ == "__main__":
    main(sys.argv[1])
