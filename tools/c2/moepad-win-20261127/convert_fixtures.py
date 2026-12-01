#!/usr/bin/env python3
"""convert_fixtures.py — [ci-host]-only: .bin -> .npy for the card MoE cases.

Converts the existing [ci-host] moepad fixture bytes (inputs) and the BASE-run
intermediate outputs (case inputs for both arms) from raw little-endian .bin
to .npy. No regeneration, no RNG: the bytes are exactly the ones that
produced the recorded [ci-host] evidence (run/base/t{256,512}).

Inputs (from [user-home]/moepad/fixtures/):
  t{256,512}/info.bin   i32 [t,4]
  t{256,512}/ids.bin    i32 [t*8]
  t{256,512}/h16.bin    f16 [t,2304]
  t{256,512}/s_h.bin    f32 [t,2]
  t{256,512}/wts.bin    f32 [t*8]
  gu_w.bin              i8 [382205952]
  gus.bin               f32 [128]
  dn_w.bin              i8 [191102976]
Base intermediates (from [user-home]/moepad/run/base/t{256,512}/):
  tile_info.bin  i8  [max_tiles*8]
  rowmap.bin     i32 [max_rows]
  pos.bin        i32 [t*8]
  act_sorted.bin f32 [max_rows,1152]
  s_rows.bin     f32 [max_rows,2]
  act16.bin      f16 [max_rows,1152]
  ys_sorted.bin  f32 [max_rows,2304]
  y_final.bin    f32 [t,2304]     (kept for reference, not a case input)

max_tiles/max_rows follow the program's production sizing
(ta=t*8; max_tiles=ta//64+128; max_rows=max_tiles*64): t=256 -> (160,10240),
t=512 -> (192,12288) — the exact shapes in the [ci-host] spec-*.json files.
"""
import os
import sys

import numpy as np

VFX = "[user-home]/moepad/fixtures"
VRUN = "[user-home]/moepad/run/base"


def conv(src, dst, dtype, shape):
    a = np.fromfile(src, dtype=dtype)
    n = int(np.prod(shape))
    if a.size != n:
        sys.exit(f"REFUSING: {src} has {a.size} elems, expected {n} ({shape})")
    a = a.reshape(shape)
    np.save(dst, a)
    print(f"{os.path.basename(dst)}: {a.dtype} {a.shape} <- {src}")


def main():
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    for t in (256, 512):
        max_tiles = (t * 8) // 64 + 128
        max_rows = max_tiles * 64
        tag = f"moe{t}"
        f = os.path.join(VFX, f"t{t}")
        r = os.path.join(VRUN, f"t{t}")
        conv(f"{f}/info.bin", f"{outdir}/{tag}_info.npy", np.int32, (t, 4))
        conv(f"{f}/ids.bin", f"{outdir}/{tag}_ids.npy", np.int32, (t * 8,))
        conv(f"{f}/h16.bin", f"{outdir}/{tag}_h16.npy", np.float16, (t, 2304))
        conv(f"{f}/s_h.bin", f"{outdir}/{tag}_sh.npy", np.float32, (t, 2))
        conv(f"{f}/wts.bin", f"{outdir}/{tag}_wts.npy", np.float32, (t * 8,))
        conv(f"{r}/tile_info.bin", f"{outdir}/{tag}_tile_info.npy", np.int8,
             (max_tiles * 8,))
        conv(f"{r}/rowmap.bin", f"{outdir}/{tag}_rowmap.npy", np.int32,
             (max_rows,))
        conv(f"{r}/pos.bin", f"{outdir}/{tag}_pos.npy", np.int32, (t * 8,))
        conv(f"{r}/act_sorted.bin", f"{outdir}/{tag}_act_sorted.npy",
             np.float32, (max_rows, 1152))
        conv(f"{r}/s_rows.bin", f"{outdir}/{tag}_s_rows.npy", np.float32,
             (max_rows, 2))
        conv(f"{r}/act16.bin", f"{outdir}/{tag}_act16.npy", np.float16,
             (max_rows, 1152))
        conv(f"{r}/ys_sorted.bin", f"{outdir}/{tag}_ys_sorted.npy", np.float32,
             (max_rows, 2304))
        conv(f"{r}/y_final.bin", f"{outdir}/{tag}_y_final.npy", np.float32,
             (t, 2304))
    conv(f"{VFX}/gu_w.bin", f"{outdir}/moe_gu_w.npy", np.int8, (382205952,))
    conv(f"{VFX}/gus.bin", f"{outdir}/moe_gus.npy", np.float32, (128,))
    conv(f"{VFX}/dn_w.bin", f"{outdir}/moe_dn_w.npy", np.int8, (191102976,))
    print(f"fixtures written to {outdir}")


if __name__ == "__main__":
    main()
