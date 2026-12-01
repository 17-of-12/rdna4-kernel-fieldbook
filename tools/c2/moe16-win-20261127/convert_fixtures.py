#!/usr/bin/env python3
"""convert_fixtures.py — [ci-host]: .bin chain intermediates -> card .npy fixtures.

Window: MoE M=16 row tile A/B on the card (tools/c2/moe16-win-20261127/).

Byte-identical conversion (no RNG, no reinterpretation beyond the pinned
dtype/shape): the [ci-host] moe16 harness's per-arm chain intermediates
([user-home]/moe16/run/{base,variant}/t{t}/*.bin — the outputs of that
arm's own bucket/gu/row_scale/dn kernels, sentinel-filled) become the
card cases' inputs; arm A reads the base-arm bytes, arm B the variant-arm
ones. The shared per-t inputs (info/ids/h16/s_h/wts) and the weight
blobs come from the moe_pad campaign's deterministic fixtures
([user-home]/moepad/fixtures).

Writes, under <outdir>/fixtures/:
  moe_gu_w.npy      382205952xi8   (shared)
  moe_dn_w.npy      191102976xi8   (shared)
  moe_gus.npy       128xf32        (shared)
  t{t}_info.npy     {t}x4xi32      (shared)
  t{t}_ids.npy      {8t}xi32       (shared)
  t{t}_h16.npy      {t}x2304xf16   (shared)
  t{t}_sh.npy       {t}x2xf32      (shared)
  t{t}_wts.npy      {8t}xf32       (shared)
  t{t}_{A,B}_tile_info.npy   {max_tiles(arm,t)*8}xi8
  t{t}_{A,B}_rowmap.npy      {max_rows(arm,t)}xi32
  t{t}_{A,B}_pos.npy         {8t}xi32
  t{t}_{A,B}_act_sorted.npy  {max_rows}x1152xf32
  t{t}_{A,B}_s_rows.npy      {max_rows}x2xf32
  t{t}_{A,B}_act16.npy       {max_rows}x1152xf16
  t{t}_{A,B}_ys_sorted.npy   {max_rows}x2304xf32
and under <outdir>/refs/:
  y_final_t{t}_{A,B}.npy   {t}x2304xf32  (the [ci-host] arm's chain output —
  the A file is the GATE reference: the card's arm-A y_final must be
  bit-exact against it; the B file is informational.)
plus fixtures/MANIFEST.json (every file's on-disk bytes + sha256 — the
npy artifacts themselves, not the raw inputs — for the transfer
integrity check in orchestrate preflight).

Sizes are asserted against the exact byte counts; a mismatch REFUSES
(fail-closed: a fixture that does not match its pinned shape is a fixture
for a different program/shape).

Usage: convert_fixtures.py <outdir>
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

VENUS_RUN = "[user-home]/moe16/run"
MOEPAD_FIX = "[user-home]/moepad/fixtures"
TS = (64, 256, 512)
TILE = {"A": 64, "B": 16}  # arm -> row tile size


def shape_arm(arm, t):
    T = TILE[arm]
    ta = 8 * t
    max_tiles = ta // T + 128
    return ta, max_tiles, T * max_tiles


def rd(p, want_bytes):
    n = os.path.getsize(p)
    if n != want_bytes:
        sys.exit(f"REFUSING: {p} is {n} B, expected {want_bytes} B")
    return open(p, "rb").read()


def main():
    outdir = sys.argv[1]
    fx = f"{outdir}/fixtures"
    rf = f"{outdir}/refs"
    os.makedirs(fx, exist_ok=True)
    os.makedirs(rf, exist_ok=True)
    manifest = {}

    def put(rel, blob, shape, dtype, src):
        p = f"{fx}/{rel}"
        arr = np.frombuffer(blob, dtype=dtype).reshape(shape)
        np.save(p, arr)
        data = open(p, "rb").read()
        manifest[f"fixtures/{rel}"] = {"bytes": len(data), "shape": list(shape),
                         "dtype": str(np.dtype(dtype)),
                         "sha256": hashlib.sha256(data).hexdigest(),
                         "raw_bytes": len(blob), "src": src}

    # ---- shared weights (moe_pad campaign fixtures) ----
    put("moe_gu_w.npy", rd(f"{MOEPAD_FIX}/gu_w.bin", 382205952),
        (382205952,), np.int8, f"{MOEPAD_FIX}/gu_w.bin")
    put("moe_dn_w.npy", rd(f"{MOEPAD_FIX}/dn_w.bin", 191102976),
        (191102976,), np.int8, f"{MOEPAD_FIX}/dn_w.bin")
    put("moe_gus.npy", rd(f"{MOEPAD_FIX}/gus.bin", 128 * 4),
        (128,), np.float32, f"{MOEPAD_FIX}/gus.bin")

    for t in TS:
        ta = 8 * t
        hd = f"{MOEPAD_FIX}/t{t}"
        put(f"t{t}_info.npy", rd(f"{hd}/info.bin", t * 4 * 4),
            (t, 4), np.int32, f"{hd}/info.bin")
        put(f"t{t}_ids.npy", rd(f"{hd}/ids.bin", ta * 4),
            (ta,), np.int32, f"{hd}/ids.bin")
        put(f"t{t}_h16.npy", rd(f"{hd}/h16.bin", t * 2304 * 2),
            (t, 2304), np.float16, f"{hd}/h16.bin")
        put(f"t{t}_sh.npy", rd(f"{hd}/s_h.bin", t * 2 * 4),
            (t, 2), np.float32, f"{hd}/s_h.bin")
        put(f"t{t}_wts.npy", rd(f"{hd}/wts.bin", ta * 4),
            (ta,), np.float32, f"{hd}/wts.bin")

        for arm, vdir in (("A", "base"), ("B", "variant")):
            ta_a, mt, mr = shape_arm(arm, t)
            d = f"{VENUS_RUN}/{vdir}/t{t}"
            put(f"t{t}_{arm}_tile_info.npy", rd(f"{d}/tile_info.bin", mt * 8),
                (mt * 8,), np.int8, f"{d}/tile_info.bin")
            put(f"t{t}_{arm}_rowmap.npy", rd(f"{d}/rowmap.bin", mr * 4),
                (mr,), np.int32, f"{d}/rowmap.bin")
            put(f"t{t}_{arm}_pos.npy", rd(f"{d}/pos.bin", ta * 4),
                (ta,), np.int32, f"{d}/pos.bin")
            put(f"t{t}_{arm}_act_sorted.npy",
                rd(f"{d}/act_sorted.bin", mr * 1152 * 4),
                (mr, 1152), np.float32, f"{d}/act_sorted.bin")
            put(f"t{t}_{arm}_s_rows.npy", rd(f"{d}/s_rows.bin", mr * 2 * 4),
                (mr, 2), np.float32, f"{d}/s_rows.bin")
            put(f"t{t}_{arm}_act16.npy", rd(f"{d}/act16.bin", mr * 1152 * 2),
                (mr, 1152), np.float16, f"{d}/act16.bin")
            put(f"t{t}_{arm}_ys_sorted.npy",
                rd(f"{d}/ys_sorted.bin", mr * 2304 * 4),
                (mr, 2304), np.float32, f"{d}/ys_sorted.bin")
            # references: the [ci-host] arm's final chain output
            yblob = rd(f"{d}/y_final.bin", t * 2304 * 4)
            p = f"{rf}/y_final_t{t}_{arm}.npy"
            np.save(p, np.frombuffer(yblob, dtype=np.float32).reshape(t, 2304))
            ydata = open(p, "rb").read()
            manifest[f"refs/y_final_t{t}_{arm}.npy"] = {
                "bytes": len(ydata), "shape": [t, 2304],
                "dtype": "float32",
                "sha256": hashlib.sha256(ydata).hexdigest(),
                "raw_bytes": len(yblob), "src": f"{d}/y_final.bin"}

    with open(f"{fx}/MANIFEST.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {fx}/MANIFEST.json: {len(manifest)} files, "
          f"{sum(v['bytes'] for v in manifest.values()):,} B on disk")


if __name__ == "__main__":
    main()
