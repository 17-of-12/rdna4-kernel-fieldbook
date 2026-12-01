#!/usr/bin/env python3
"""Build the variant ref fixtures from the captured base CARD output.

usage: make_refs.py <base_flat.npy> <outdir> <reftag>

base_flat.npy is the 61,440-byte flat combine-output dump (A0 oracle run,
c25_cmb4live / c25_cmb4swalive). Writes the two reference fixtures the
variant chain cases oracle against:
    <outdir>/<reftag>_refc8.npy   (16, 96, 32) int8   codes [0:49152)
    <outdir>/<reftag>_refm.npy    (16, 96, 2)  f32    meta  [49152:61440)
"""
import os
import sys

import numpy as np

QV = 16 * 96 * 32         # 49,152
OUT_SIZE = 61440


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__.strip().splitlines()[2].strip())
    flat, outdir, reftag = sys.argv[1], sys.argv[2], sys.argv[3]
    b = np.load(flat)
    if b.shape != (OUT_SIZE,) or b.dtype != np.int8:
        raise SystemExit(f"bad dump {b.shape}/{b.dtype} (want (61440,)/int8)")
    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f"{reftag}_refc8.npy"),
            b[:QV].reshape(16, 96, 32))
    np.save(os.path.join(outdir, f"{reftag}_refm.npy"),
            np.frombuffer(bytes(b[QV:]), dtype=np.float32).reshape(16, 96, 2))
    print(f"{reftag}: wrote {reftag}_refc8.npy (16x96x32 i8) + "
          f"{reftag}_refm.npy (16x96x2 f32) from {os.path.basename(flat)}")


if __name__ == "__main__":
    main()
