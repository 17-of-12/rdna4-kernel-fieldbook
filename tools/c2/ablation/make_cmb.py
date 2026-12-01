#!/usr/bin/env python3
"""make_cmb.py - standalone combine-kernel fixtures + oracle reference.

For the final-consolidation combine-overhead measurement (task 3): the
c25_cmb case of gen_checks25.py launches g_ink_attn_combine at t=16 and
reduces the C-split partials (pm/pl/po) per (token, head). This script
writes exactly the files that case reads, with a FRESH dedicated RNG
(documented seed), so no stream fidelity with the canonical C2.5 fixture
is claimed or needed - the reference is computed from the same draw
within the same run, and the check's gates (per-code-byte max_distance
1, meta atol/rtol) apply unrelaxed.

Shape/geometry: pos = 8192-16 = 8176 (+ token), sliding = 0, live = 1,
so s_eff = min((pos+8)//8, C) = C for C in {64, 256, 512}: the combine
reduction loops run the FULL C iterations in every variant - the only
axis between runs is the split count (one axis per variant).

The reference reproduces fixtures25.combine_case verbatim (f64 reference
sums + the exact f32 quant chain: amax -> /127 f32 div -> roundf ->
fptosi), the same emulation that passes the per-code-byte gate at C=64.

usage: python3 make_cmb.py OUTDIR NAME SPLITS [SEED] [PROGRAM]
  default NAME=cmb, SEED=900000+SPLITS.
"""
import os
import sys

import numpy as np

SEED_DEFAULT = 900000


def main():
    out = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "cmb"
    C = int(sys.argv[3] if len(sys.argv) > 3 else "64")
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else SEED_DEFAULT + C
    program = os.environ.get("C2_PROGRAM", "").strip() or (sys.argv[5] if len(sys.argv) > 5 else "")
    os.makedirs(out, exist_ok=True)

    rng = np.random.default_rng(seed)
    ctx = 8192
    pos = ctx - 16
    pm = rng.standard_normal((16, 24, C)).astype(np.float32)
    pl = np.exp(rng.standard_normal((16, 24, C))).astype(np.float32)
    po = rng.standard_normal((16, 24, C, 32, 4)).astype(np.float32)
    sinks = rng.uniform(-1, 1, (16, 24)).astype(np.float32)
    gate = rng.standard_normal((16, 24, 32, 4)).astype(np.float32)
    info = np.zeros((16, 4), dtype=np.int32)
    info[:, 0] = 0
    info[:, 1] = pos + np.arange(16)
    info[:, 2] = 1

    def save(n, a):
        np.save(os.path.join(out, f"{n}.npy"), a)
        print(f"  {n} {a.shape} {a.dtype} {a.nbytes/1e6:.2f} MB", flush=True)

    # ---- reference: verbatim fixtures25.combine_case math -------------
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    codes = np.zeros((16, 96, 8), dtype=np.int32)
    codes8 = np.zeros((16, 96, 32), dtype=np.int8)
    meta = np.zeros((16, 96, 2), dtype=np.float32)
    for tok in range(16):
        p = pos + tok
        s_eff = min(((p - 0 + 1) + 7) // 8, C)
        for hd in range(24):
            pmx = pm[tok, hd, :s_eff].astype(np.float64)
            sink = float(sinks[tok, hd])
            mx = max(sink, float(pmx.max()))
            e = np.exp(pmx - mx)
            d = np.exp(sink - mx) + float((pl[tok, hd, :s_eff] * e).sum())
            a = (po[tok, hd, :s_eff].reshape(s_eff, 128)
                 * e[:, None]).sum(0)
            att = a / d
            res = (att * sigmoid(gate[tok, hd].astype(np.float64).reshape(128)))
            for g4 in range(4):
                g = hd * 4 + g4
                r32 = res[g4 * 32:(g4 + 1) * 32].astype(np.float32)
                # Kernel chain (exact f32): amax (exact max) -> d = amax/127
                # (f32 div) -> sc = v/d (f32 div) -> roundf -> fptosi.
                amax = np.abs(r32).max()
                if amax == 0:
                    continue
                d64 = np.float32(float(amax) / 127.0)
                sc = r32 / d64
                qq = np.rint(sc).astype(np.int8)
                sub = qq.reshape(8, 4)
                u = sub.astype(np.uint8).reshape(8, 4)
                codes[tok, g] = (u.view(np.uint32).reshape(8).view(np.int32))
                codes8[tok, g] = qq
                meta[tok, g, 0] = np.float32(np.float16(np.float32(d64)))
                meta[tok, g, 1] = float(int(qq.sum()))

    print(f"[cmb] {name} C={C} seed={seed} pos={pos} (s_eff = min((pos+8)//8, C) "
          f"= {min((pos + 16 + 7) // 8, C)} for tok 0..15)", flush=True)
    save(f"{name}_pm", pm)
    save(f"{name}_pl", pl)
    save(f"{name}_po", po)
    save(f"{name}_sinks", sinks)
    save(f"{name}_gate", gate)
    save(f"{name}_info", info)
    save(f"{name}_codes", codes)
    save(f"{name}_codes_i8", codes8)
    save(f"{name}_meta", meta)
    # Fixture provenance stamp (RESULTS.md §31): which program these fixtures
    # are valid against; readers refuse a dir with a missing/UNKNOWN/mismatched stamp.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import fixture_program as fpx
    fpx.write_stamp(out, program=program or None)
    v = fpx.read_stamp(out)[0]
    print(f"[cmb] PROGRAM.sha256 = {v[:16]}... ({os.path.basename(program) if program else 'UNKNOWN'})", flush=True)
    print(f"[cmb] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
