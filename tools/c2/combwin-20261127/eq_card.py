#!/usr/bin/env python3
"""On-card c25_cmb-class equivalence for the T1 level-1 combine chain.

usage: eq_card.py [--exact] <base_flat.npy> <variant_flat.npy> --shape NAME [--out record.json]

Both files are 61,440-byte flat combine-output dumps (check.file.write.npy):
    [0      : 49,152)  qv  (16, 96, 32) int8   Q8 codes
    [49,152 : 61,440)  mv  (16, 96, 2)  f32    (d16, qsf)
Default gate (the campaign's c25_cmb reassociation class, RESULTS §30):
per-code-byte max_distance <= 1 and meta allclose atol 2.0 / rtol 2e-3.
--exact tightens the code gate to 0 differing bytes (bit-exact): required
for the same-run base control (the base kernel inside B vs A).
Exit 0 = gate pass, 1 = gate fail.
"""
import argparse
import json
import os
import sys

import numpy as np

T = 16
NG = 96
QV = T * NG * 32          # 49,152
OUT_SIZE = 61440


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true",
                    help="require 0 differing code bytes (bit-exact)")
    ap.add_argument("base_flat")
    ap.add_argument("variant_flat")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    b = np.load(a.base_flat)
    v = np.load(a.variant_flat)
    if b.shape != (OUT_SIZE,) or v.shape != (OUT_SIZE,) or b.dtype != np.int8:
        raise SystemExit(f"bad dump: base {b.shape}/{b.dtype}, "
                         f"variant {v.shape}/{v.dtype} (want (61440,)/int8)")

    bc = b[:QV].reshape(T, NG, 32)
    vc = v[:QV].reshape(T, NG, 32)
    bm = np.frombuffer(bytes(b[QV:]), dtype=np.float32).reshape(T, NG, 2)
    vm = np.frombuffer(bytes(v[QV:]), dtype=np.float32).reshape(T, NG, 2)

    diff = np.abs(bc.astype(np.int16) - vc.astype(np.int16))
    max_dist = int(diff.max())
    n_diff = int((diff > 0).sum())
    worst = None
    if n_diff:
        tok, g, i8 = (int(x) for x in np.unravel_index(int(diff.argmax()), diff.shape))
        hd, qg = divmod(g, 4)
        worst = {"token": tok, "head": hd, "lane": qg * 8 + i8 // 4,
                 "base": int(bc[tok, g, i8]), "variant": int(vc[tok, g, i8])}

    meta_abs = np.abs(bm - vm)
    meta_max = float(meta_abs.max())
    meta_ok = bool((meta_abs <= 2.0 + 2e-3 * np.abs(vm)).all())
    dq_b = bc.astype(np.float32) * bm[:, :, 0][:, :, None]
    dq_v = vc.astype(np.float32) * vm[:, :, 0][:, :, None]

    pass_code = (n_diff == 0) if a.exact else (max_dist <= 1)
    rec = {
        "gate": ("bit-exact (0 bytes)" if a.exact
                 else "c25_cmb-class (reassociation): max_distance<=1, meta atol 2.0 / rtol 2e-3"),
        "shape": a.shape,
        "codes": {"n_bytes": int(diff.size), "max_distance": max_dist,
                  "n_diff_bytes": n_diff, "n_diff_frac": n_diff / diff.size,
                  "worst": worst,
                  "base_range": [int(bc.min()), int(bc.max())],
                  "variant_range": [int(vc.min()), int(vc.max())]},
        "meta": {"atol": 2.0, "rtol": 2e-3, "max_abs_diff": meta_max,
                 "d16_max_abs_diff": float(np.abs(bm[:, :, 0] - vm[:, :, 0]).max()),
                 "qsf_max_abs_diff": float(np.abs(bm[:, :, 1] - vm[:, :, 1]).max()),
                 "allclose": meta_ok},
        "dequantized_max_abs_diff": float(np.abs(dq_b - dq_v).max()),
        "verdict": {"codes_pass": pass_code, "meta_allclose": meta_ok,
                    "pass": pass_code and meta_ok},
    }
    print(json.dumps(rec, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=2)
    sys.exit(0 if rec["verdict"]["pass"] else 1)


if __name__ == "__main__":
    main()
