#!/usr/bin/env python3
"""extract_caps.py - recover the card-captured rows from the walk's capbuf dumps.

The walk scenario (modules_nq/walk_eq.loom) carries one
  check.file.write.npy value(%capbuf) path("eq-capture/capbuf.npy") mode(always)
after its expect in the compare body. The installed testbench executes writes
in a compare region AFTER the comparison, saving BOTH realizations of the
captured value under directories identifying the scenario, trial, and
actual-vs-expected realization (ops.h). mode(always) means the dumps survive
a passing compare - nothing else materializes the captures on a pass.

This script (card side):
  1. finds the two realization dumps under <staging>/eq-capture/**/capbuf.npy
  2. independently byte-compares them (first-mismatch index, mismatch count)
  3. recovers EVERY cap (per the walk metas' cap tables) as a proper .npy at
     its original cpath - the f32 captures (x/h/logits rows) are written
     back with an f32 dtype header, because the timing scenario reads
     cap_base/x_{k}.npy as tensor<2304xf32>
  4. records the sha256 of every recovered file in <outdir>/caps_manifest.json

usage (on [gpu-host]):  extract_caps.py <staging_root> <outdir>
"""
import glob
import hashlib
import json
import os
import re
import sys


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def npy_header(dtype, ndim, shape):
    """Minimal legacy npy header (v1.0), written the way numpy writes it:
    magic(6) + version(2) + header_len(2, little-endian) + header text
    (a dict string, space-padded, trailing newline; 10+header_len divisible
    by 64 for alignment). dtype: '<f4' | '|i1' | '<i4'."""
    import struct
    d = f"{{'descr': {dtype!r}, 'fortran_order': False, 'shape': {tuple(shape)!r}, }}"
    pad = (64 - ((10 + len(d) + 1) % 64)) % 64
    if pad == 0:
        pad = 64  # at least one space before the newline
    header_len = len(d) + pad + 1
    assert (10 + header_len) % 64 == 0, (header_len,)
    return (b"\x93NUMPY" + b"\x01\x00"
            + struct.pack("<H", header_len)
            + d.encode() + b" " * pad + b"\n")


DTYPES = {
    "x": ("x", "f32"), "h": ("h", "f32"), "h_solo": ("h_solo", "f32"),
    "logits": ("logits", "f32"),
    "xq": ("xq", "i8"), "outputs": ("outputs", "i32"),
}


def cap_dtype(cpath):
    m = re.search(r"/(x|h|xq|logits|outputs)(_?\d*)?\.npy$", cpath)
    if not m:
        raise SystemExit(f"unrecognized capture path {cpath}")
    base = m.group(1)
    if base == "x":
        return ("<f4", "f32")
    if base in ("h", "logits"):
        return ("<f4", "f32")
    if base == "xq":
        return ("|i1", "i8")
    return ("<i4", "i32")


def main(staging, outdir):
    os.makedirs(outdir, exist_ok=True)
    metas = {
        "base": json.load(open(os.path.join(staging, "modules_nq",
                                            "walk_base.meta.json"))),
        "cand": json.load(open(os.path.join(staging, "modules_nq",
                                            "walk_cand.meta.json"))),
    }
    cap_bytes = metas["base"]["cap_bytes"]
    dumps = sorted(glob.glob(os.path.join(staging, "eq-capture", "**",
                                          "capbuf.npy"), recursive=True))
    if len(dumps) != 2:
        raise SystemExit(f"expected exactly 2 capbuf dumps under "
                         f"{staging}/eq-capture, found {len(dumps)}: {dumps}")
    # identify realizations from the path: check.compare<@walk_base,
    # @walk_cand> => actual = base, expected = cand. If neither label is
    # in the path, order by path and record the ambiguity (the content is
    # identical when G1 passed, so the timing rows are unaffected).
    ident = {}
    labeled = True
    for d in dumps:
        low = d.lower()
        if "actual" in low or "walk_base" in low:
            ident[d] = "base"
        elif "expected" in low or "walk_cand" in low:
            ident[d] = "cand"
        else:
            labeled = False
    if not labeled:
        ident[dumps[0]], ident[dumps[1]] = "base?", "cand?"
    sizes = {d: os.path.getsize(d) for d in dumps}
    for d, s in sizes.items():
        if s != cap_bytes:
            raise SystemExit(f"dump {d} size {s} != cap_bytes {cap_bytes}")
    a, b = open(dumps[0], "rb").read(), open(dumps[1], "rb").read()
    mism = sum(1 for x, y in zip(a, b) if x != y)
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    comp = {"dump_actual_or_first": dumps[0], "dump_expected_or_second": dumps[1],
            "identified": labeled, "ident": {os.path.relpath(d, staging): v
                                             for d, v in ident.items()},
            "bytes": cap_bytes, "mismatch_count": mism,
            "first_mismatch_index": first}
    print(f"[extract] dumps: {dumps}")
    print(f"[extract] byte compare: {mism} mismatched bytes"
          + (f", first at {first}" if first is not None else ""))

    manifest = {}
    for arm, meta in metas.items():
        dump = dumps[0] if ident[dumps[0]] == arm else dumps[1]
        data = a if dump == dumps[0] else b
        for c in meta["caps"]:
            off, nbytes, cpath = c["off"], c["bytes"], c["cpath"]
            dst = os.path.join(staging, cpath)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            raw = data[off:off + nbytes]
            hdr, dname = cap_dtype(cpath)
            if dname in ("f32",):
                cnt = nbytes // 4
                body = raw
            elif dname == "i8":
                cnt = nbytes
                body = raw
            else:
                cnt = nbytes // 4
                body = raw
            with open(dst, "wb") as fh:
                fh.write(npy_header(hdr, 1, (cnt,)))
                fh.write(body)
            manifest[cpath] = {"arm": arm, "dump": os.path.relpath(dump, staging),
                               "off": off, "bytes": nbytes, "dtype": dname,
                               "sha256": sha256(dst)}
    with open(os.path.join(outdir, "caps_manifest.json"), "w") as fh:
        json.dump({"compare": comp, "caps": manifest}, fh, indent=1)
    print(f"[extract] recovered {len(manifest)} captures -> caps_manifest.json")
    if mism != 0:
        print(f"[extract] NOTE: the two realization dumps DIFFER ({mism} bytes) - "
              f"G1 must have failed; do not read the recovered rows as "
              f"bit-exact evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
