#!/usr/bin/env python3
"""T1 level-1 combine: f32 intermediate diff (pre-quantization).

Usage:
    python3 check_comb_l1_f32.py <diag_sdir> <sliding:0|1>

Compares the diagnostic f32 outputs of the base combine and the l1+merge
chain (each 16*24*128 f32 = 196,608 B): the reassociation error BEFORE
the Q8 quantization, i.e. how far the shipped-codes-adjacent activation
actually moved. Not a gate - an honest measurement for NOTES.md.
"""
import json
import os
import sys

import numpy as np


def canon(x):
    """Map f32 to a monotonically increasing int64 (signed-magnitude fix)."""
    bits = x.view(np.uint32).astype(np.int64)
    return np.where(x < 0, (1 << 31) - bits, bits)


def main():
    sdir, s = sys.argv[1], sys.argv[2]
    b = np.fromfile(os.path.join(sdir, "diag_base", "out_f32.raw"),
                    dtype=np.float32)
    l = np.fromfile(os.path.join(sdir, "diag_merge", "out_f32_l1.raw"),
                    dtype=np.float32)
    assert b.shape == l.shape == (16 * 24 * 128,)

    d = np.abs(b - l)
    rel = d / np.maximum(np.abs(b), 1e-30)
    udist = np.abs(canon(b) - canon(l))
    worst = int(d.argmax())
    rec = {
        "shape": f"t16x24x128 f32, s_eff={256 if s == '0' else '128'}",
        "n": int(d.size),
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "max_rel_diff": float(rel.max()),
        "mean_rel_diff": float(rel.mean()),
        "max_ulp_dist": int(udist.max()),
        "n_ulp_ge_2": int((udist >= 2).sum()),
        "n_nonzero": int((d > 0).sum()),
        "base_abs_max": float(np.abs(b).max()),
        "allclose_5e-3": bool(np.all(d <= 5e-3 + 5e-3 * np.abs(l))),
        "worst": {
            "index": worst,
            "token": worst // (24 * 128),
            "base": float(b[worst]),
            "l1": float(l[worst]),
        },
    }
    out = os.path.join(os.path.dirname(sdir), f"f32_diff_s{s}.json")
    json.dump(rec, open(out, "w"), indent=2)
    print(json.dumps(rec, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
