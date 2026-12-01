#!/usr/bin/env python3
"""compare_dumps.py — A-vs-B card dump equivalence (runs on [gpu-host]).

Reads the r1 dumps of one pair (A run + B run, same t) and checks the
expected byte semantics from the [ci-host] evidence:
  bucket: tile_info / rowmap / pos         bit-exact (untouched kernel)
  rs:     s_rows / act16                   bit-exact (fill == base zero-store
                                            values, so even dead rows match)
  cmb:    y_final                          bit-exact (untouched kernel, reads
                                            live rows only via pos)
  gu:     act_sorted                       bit-exact on LIVE rows
                                            (rowmap >= 0); base-only dead rows
                                            may differ by design (reported)
  dn:     ys_sorted                        same as gu

Also cross-checks arm A's cmb y_final against the [ci-host] base reference
(informational: card-vs-emulator agreement for the untouched combine path;
NOT a gate — the A/B comparison is the gate).

Usage: compare_dumps.py <win-dir> <t> <a-run-dir> <b-run-dir>
Writes <win-dir>/dumpdiff_t<t>.json and prints the summary.
"""
import json
import os
import sys

import numpy as np


def live_rows(win, t):
    rm = np.load(f"{win}/fixtures/moe{t}_rowmap.npy")
    return rm >= 0


def cmp_full(name, a, b):
    A, B = np.load(a), np.load(b)
    assert A.shape == B.shape and A.dtype == B.dtype, f"{name}: shape/dtype mismatch"
    return {"shape": list(A.shape), "dtype": str(A.dtype),
            "bit_exact": bool((A == B).all()),
            "diff_elems": int((A != B).sum())}


def cmp_live(name, a, b, live):
    A, B = np.load(a), np.load(b)
    assert A.shape == B.shape and A.dtype == B.dtype, f"{name}: shape/dtype mismatch"
    Al, Bl = A[live], B[live]
    fill = 0.0 if A.dtype == np.float32 else (0.0 if A.dtype == np.float16 else 0)
    dead = ~live
    return {"shape": list(A.shape), "dtype": str(A.dtype),
            "live_rows": int(live.sum()),
            "live_bit_exact": bool((Al == Bl).all()),
            "live_diff_elems": int((Al != Bl).sum()),
            "dead_rows": int(dead.sum()),
            "dead_diff_rows": int((A[dead] != B[dead]).any(axis=1).sum()),
            "dead_A_nonfill_rows": int((A[dead] != np.float32(fill)).any(axis=1).sum())
            if A.dtype in (np.float32, np.float16) else None}


def main():
    win, t, adir, bdir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    t = int(t)
    live = live_rows(win, t)
    tag = f"moe{t}"
    out = {"t": t, "a": adir, "b": bdir, "checks": {}}
    pairs = [
        ("bucket_tile_info", f"{adir}/moe{t}_bucket/dumps/{tag}_bucket_tile_info.npy",
         f"{bdir}/moe{t}_bucket/dumps/{tag}_bucket_tile_info.npy", "full"),
        ("bucket_rowmap", f"{adir}/moe{t}_bucket/dumps/{tag}_bucket_rowmap.npy",
         f"{bdir}/moe{t}_bucket/dumps/{tag}_bucket_rowmap.npy", "full"),
        ("bucket_pos", f"{adir}/moe{t}_bucket/dumps/{tag}_bucket_pos.npy",
         f"{bdir}/moe{t}_bucket/dumps/{tag}_bucket_pos.npy", "full"),
        ("rs_s_rows", f"{adir}/moe{t}_rs/dumps/{tag}_rs_s_rows.npy",
         f"{bdir}/moe{t}_rs/dumps/{tag}_rs_s_rows.npy", "full"),
        ("rs_act16", f"{adir}/moe{t}_rs/dumps/{tag}_rs_act16.npy",
         f"{bdir}/moe{t}_rs/dumps/{tag}_rs_act16.npy", "full"),
        ("cmb_y_final", f"{adir}/moe{t}_cmb/dumps/{tag}_cmb_y_final.npy",
         f"{bdir}/moe{t}_cmb/dumps/{tag}_cmb_y_final.npy", "full"),
        ("gu_act_sorted", f"{adir}/moe{t}_gu/dumps/{tag}_gu_act_sorted.npy",
         f"{bdir}/moe{t}_gu/dumps/{tag}_gu_act_sorted.npy", "live"),
        ("dn_ys_sorted", f"{adir}/moe{t}_dn/dumps/{tag}_dn_ys_sorted.npy",
         f"{bdir}/moe{t}_dn/dumps/{tag}_dn_ys_sorted.npy", "live"),
    ]
    for name, a, b, mode in pairs:
        if not (os.path.exists(a) and os.path.exists(b)):
            out["checks"][name] = {"missing": [p for p in (a, b) if not os.path.exists(p)]}
            continue
        out["checks"][name] = (cmp_full(name, a, b) if mode == "full"
                               else cmp_live(name, a, b, live))
    # informational: arm A y_final vs [ci-host] base reference (card vs emulator)
    ref = f"{win}/fixtures/moe{t}_y_final.npy"
    a_y = f"{adir}/moe{t}_cmb/dumps/{tag}_cmb_y_final.npy"
    if os.path.exists(ref) and os.path.exists(a_y):
        R, A = np.load(ref), np.load(a_y)
        out["a_vs_venus_ref"] = {
            "shape_match": list(R.shape) == list(A.shape),
            "bit_exact": bool((R == A).all()) if R.shape == A.shape else None,
            "diff_elems": int((R != A).sum()) if R.shape == A.shape else None,
        }
    with open(f"{win}/dumpdiff_t{t}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
