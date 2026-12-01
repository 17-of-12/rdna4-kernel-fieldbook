#!/usr/bin/env python3
"""make_cmb_live.py - combine fixtures with a PARTIAL live-row count.

The canonical cmb fixtures (make_cmb.py / fixtures25.combine_case) set
info[:,2] = 1 for all 16 rows, so the C=512 combine verdict was never
measured with realistic live counts (TODO bundle F1). Production decode
steps feed the combine with far fewer live rows than capacity; this
generator builds the same t=16 capacity cases with info[:,2] = 1 for
exactly the first L rows (L in {1, 4, 16}).

The kernel's dead-row path is deterministic (verified against the
production body, llm.loom g_ink_attn_combine): res is yielded as the
zero vector, then the SAME unconditional Q8 quant chain runs on it,
storing all-zero codes and meta (f16(0/127)=0.0, code-sum 0.0). The
live-row path skips its work only in the two C-loops (max-reduce and
weighted-accumulate over s < s_eff) - that is precisely the axis this
ablation separates from the per-row quantize/store cost, which all 16
rows always pay.

Everything else is make_cmb.py: sliding=0 uses pos = 8192-16 = 8176
(+token); sliding=1 uses the canonical cmb_swa geometry (ctx 1104,
pos = 1088..1103) where the 1024 window is FULL, so s_eff = min(128, C):
at C=256 the SWA combine runs 128 split iterations, not 256 - the axis
bundle E needs. Fresh dedicated RNG; no stream fidelity with the
canonical fixtures is claimed or needed (reference computed from the
same draws in the same run).

usage: python3 make_cmb_live.py OUTDIR NAME L SPLITS SLIDING [SEED] [PROGRAM]
  L=16 names: sliding 0 -> "cmb", sliding 1 -> "cmb_swa" (the canonical
  case names); L in {1,4} names: "cmb{L}" (sliding 0 only).
  default SEED=910000 + L*10000 + SPLITS*100 + SLIDING.
"""
import os
import sys

import numpy as np

SEED_DEFAULT = 910000


def main():
    if len(sys.argv) not in (6, 7, 8):
        raise SystemExit(__doc__.rsplit("\n", 6)[-2].strip())
    out, name, L, C, sliding = (sys.argv[1], sys.argv[2], int(sys.argv[3]),
                                int(sys.argv[4]), int(sys.argv[5]))
    seed = (int(sys.argv[6]) if len(sys.argv) == 7
            else SEED_DEFAULT + L * 10000 + C * 100 + sliding)
    assert L in (1, 4, 16), f"bundle F1 live counts are 1, 4, 16 (got {L})"
    assert sliding in (0, 1)
    # Canonical geometries (fixtures25.combine_case): cmb uses ctx 8192
    # (pos 8176..8191, sliding 0 -> w_low 0); cmb_swa uses ctx 1104
    # (pos 1088..1103, sliding 1 -> FULL 1024 window, w_low = p-1023).
    ctx = 8192 if sliding == 0 else 1104
    pos = ctx - 16
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    pm = rng.standard_normal((16, 24, C)).astype(np.float32)
    pl = np.exp(rng.standard_normal((16, 24, C))).astype(np.float32)
    po = rng.standard_normal((16, 24, C, 32, 4)).astype(np.float32)
    sinks = rng.uniform(-1, 1, (16, 24)).astype(np.float32)
    gate = rng.standard_normal((16, 24, 32, 4)).astype(np.float32)
    info = np.zeros((16, 4), dtype=np.int32)
    info[:, 0] = 0
    info[:, 1] = pos + np.arange(16)
    info[:L, 2] = 1
    info[L:, 2] = 0

    def save(n, a):
        np.save(os.path.join(out, f"{n}.npy"), a)
        print(f"  {n} {a.shape} {a.dtype} {a.nbytes/1e6:.2f} MB", flush=True)

    # ---- reference: verbatim make_cmb combine chain for live rows;
    # dead rows get the kernel's deterministic zero-store. -------------
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    codes = np.zeros((16, 96, 8), dtype=np.int32)
    codes8 = np.zeros((16, 96, 32), dtype=np.int8)
    meta = np.zeros((16, 96, 2), dtype=np.float32)
    for tok in range(16):
        if tok >= L:
            continue  # dead row: kernel stores all-zero codes + meta (0,0)
        p = pos + tok
        w_low = max(0, p - 1023) if sliding else 0
        s_eff = min(((p - w_low + 1) + 7) // 8, C)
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
                    continue  # kernel: nz=0 -> zero codes, meta (0,0)
                d64 = np.float32(float(amax) / 127.0)
                sc = r32 / d64
                qq = np.rint(sc).astype(np.int8)
                sub = qq.reshape(8, 4)
                u = sub.astype(np.uint8).reshape(8, 4)
                codes[tok, g] = (u.view(np.uint32).reshape(8).view(np.int32))
                codes8[tok, g] = qq
                meta[tok, g, 0] = np.float32(np.float16(np.float32(d64)))
                meta[tok, g, 1] = float(int(qq.sum()))

    se0 = min(((pos - (max(0, pos - 1023) if sliding else 0) + 1) + 7) // 8, C)
    se15 = min(((pos + 15 - (max(0, pos + 15 - 1023) if sliding else 0) + 1) + 7) // 8, C)
    print(f"[cmb_live] {name} L={L} C={C} sliding={sliding} seed={seed} "
          f"pos={pos}..{pos+15} (s_eff tok0..15 = {se0}..{se15})", flush=True)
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
    program = os.environ.get("C2_PROGRAM", "").strip() or (sys.argv[7] if len(sys.argv) == 8 else "")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import fixture_program as fpx
    fpx.write_stamp(out, program=program or None)
    v = fpx.read_stamp(out)[0]
    print(f"[cmb_live] PROGRAM.sha256 = {v[:16]}... ({os.path.basename(program) if program else 'UNKNOWN'})", flush=True)
    print(f"[cmb_live] DONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
