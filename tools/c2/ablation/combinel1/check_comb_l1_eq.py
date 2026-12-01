#!/usr/bin/env python3
"""T1 level-1 combine: shipped-bytes equivalence gate (c25_cmb class).

Usage:
    python3 check_comb_l1_eq.py <base_out.raw> <l1_out.raw> [--out record.json]

Both files are the combine output buffer (61,440 B, t=16):
    [0 : 49,152)      qv  (16, 96, 32) int8   Q8 codes
    [49,152 : 61,440) mv  (16, 96, 2)  f32    (d16, qsf)
The variant reassociates the online-merge (4 group partials instead of
one serial chain), so bit-exactness is NOT expected. The campaign
tolerance class for combine reassociations (c25_cmb gate) is:

    per-code-byte max_distance <= 1
    meta allclose: |a-b| <= atol + rtol*|b|, atol=2.0, rtol=2e-3

Also reported: count of differing code bytes, worst token/head/group,
dequantized (codes * d16) max abs diff, and the meta d16/qsf extremes.
Exit 0 if the gate passes, 1 otherwise.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

T = 16
QH = 24
NG = QH * 4          # 96 code groups
QV = T * NG * 32     # 49,152
MV_OFF = QV
OUT_SIZE = 61440


def parse(raw):
    codes = np.frombuffer(raw[:QV], dtype=np.int8).reshape(T, NG, 32)
    meta = np.frombuffer(raw[MV_OFF:OUT_SIZE], dtype=np.float32).reshape(T, NG, 2)
    return codes, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_raw")
    ap.add_argument("l1_raw")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    br = open(a.base_raw, "rb").read()
    lr = open(a.l1_raw, "rb").read()
    if len(br) != OUT_SIZE or len(lr) != OUT_SIZE:
        raise SystemExit(f"size {len(br)}/{len(lr)} != {OUT_SIZE}")
    bc, bm = parse(br)
    lc, lm = parse(lr)

    diff = np.abs(bc.astype(np.int16) - lc.astype(np.int16))
    max_dist = int(diff.max())
    n_diff = int((diff > 0).sum())
    worst = np.unravel_index(int(diff.argmax()), diff.shape)  # (tok, g, i8)
    tok, g, i8 = worst
    hd, qg = divmod(g, 4)
    lane = qg * 8 + i8 // 4

    d16_b = bm[:, :, 0]
    d16_l = lm[:, :, 0]
    meta_abs = np.abs(bm - lm)
    meta_ok = meta_abs <= 2.0 + 2e-3 * np.abs(lm)
    meta_max = float(meta_abs.max())
    d16_max = float(np.abs(d16_b - d16_l).max())
    qsf_max = float(np.abs(bm[:, :, 1] - lm[:, :, 1]).max())

    # dequantized activation (codes * d16) - what the consumer sees
    dq_b = bc.astype(np.float32) * d16_b[:, :, None]
    dq_l = lc.astype(np.float32) * d16_l[:, :, None]
    dq_max = float(np.abs(dq_b - dq_l).max())

    pass_code = max_dist <= 1
    pass_meta = bool(meta_ok.all())
    rec = {
        "gate": "c25_cmb-class (reassociation)",
        "shape": "t=16, sliding per manifest of the run",
        "codes": {
            "n_bytes": int(diff.size),
            "max_distance": max_dist,
            "n_diff_bytes": n_diff,
            "n_diff_frac": n_diff / diff.size,
            "worst": {"token": int(tok), "head": int(hd),
                      "lane": int(lane),
                      "base": int(bc[tok, g, i8]),
                      "l1": int(lc[tok, g, i8])},
            "base_range": [int(bc.min()), int(bc.max())],
            "l1_range": [int(lc.min()), int(lc.max())],
        },
        "meta": {
            "atol": 2.0, "rtol": 2e-3,
            "max_abs_diff": meta_max,
            "d16_max_abs_diff": d16_max,
            "qsf_max_abs_diff": qsf_max,
            "allclose": pass_meta,
        },
        "dequantized_max_abs_diff": dq_max,
        "verdict": {
            "codes_max_distance_le_1": pass_code,
            "meta_allclose": pass_meta,
            "pass": pass_code and pass_meta,
        },
    }
    print(json.dumps(rec, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=2)
    sys.exit(0 if rec["verdict"]["pass"] else 1)


if __name__ == "__main__":
    main()
