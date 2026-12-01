#!/usr/bin/env python3
"""Standalone SWA-span (g_ink_attn_split_swa_span) fixture generator.

The full fixture set (fixtures25.py) is the canonical generator, but a decode
breakdown run only needs the c25_swa{ctx} case files; regenerating the whole
set for one case costs the multi-GB MoE weights for nothing. This writes
exactly what that case reads, at the given split count C:

  swa_{ctx}_arena    2x1040x1024 f16 ring; row s holds key ctx-1039+s
  swa_{ctx}_q        16x3072 f32
  swa_{ctx}_r        16x384 f32
  swa_{ctx}_origins  10xi32 zeros (reader = write64 + swa_off = 0)
  swa_{ctx}_meta     14xi32: count=1, length=16, start=ctx-16, row=0, first=0
  rel_bias           1024x16 f32
  swa_{ctx}_pm/pl/po references at split count C (sentinel-filled for
                     sp >= s_eff, exactly as the kernel stores)

Reference math: span_ref(swa=True) from tools/c2/fixtures25.py, copied
verbatim (the canonical source; the copied function is unit-checked against
the canonical one in tools/c2/ablation/test_make_swa.py). Per 4-token group:
  s_eff = min((pos0-wlo0+1+7)//8, C), chunk = ceil(n_keys/s_eff), where the
  window is 1024 tokens (wlo_i = max(0, pos_i-1023)). At deep positions
  (pos >= 1023, the case here) per-group n_keys = 1027 and
  s_need = (1024+7)//8 = 128, so the EFFECTIVE SPLIT CAP at a full 1024
  window is 128: C=64 -> s_eff=64 (chunk 16), C=256 -> s_eff=128 (chunk 9),
  and splits 128..255 store the (-inf, 0, 0) sentinel.

Draws (dedicated seed, documented; stream fidelity with the canonical
fixtures is neither claimed nor needed - the references are computed from
the same draws in the same run, make_cmb.py precedent):
  kr, vr = uniform(-1,1) f16 ring rows; q = 6*N(0,1) f32; r = 0.3*N(0,1);
  rel_bias = 0.1*N(0,1). SEED defaults to 930000 + C.

Usage:
  python3 make_swa.py OUTDIR CTX C [SEED] [PROGRAM]
"""
import os
import sys

import numpy as np

NEG = -3.40282347e38
# 1/sqrt(128), f32-exact - the canonical constant from fixtures25.py (must
# match bit-for-bit: the reference multiplies q by it in f64).
SCALE = float(np.float32(0.08838834764831843))


def span_ref(q, r, rb, kget, vget, ctx, swa, length=16, start=None, first=0,
             splits=64):
    """Exact (m, l, a) per (tok, hd, sp) as stored by the span kernel.

    Verbatim copy of tools/c2/fixtures25.py:span_ref with the module-level
    SPLITS made explicit. See the canonical docstring for the slot model,
    per-token masks and the sentinel-store semantics.
    """
    assert swa, "make_swa.py generates the SWA variant only"
    pm = np.zeros((16, 24, splits), dtype=np.float32)
    pl = np.zeros((16, 24, splits), dtype=np.float32)
    po = np.zeros((16, 24, splits, 32, 4), dtype=np.float32)
    q64 = q.astype(np.float64) * SCALE
    r64 = r.astype(np.float64)
    rb64 = rb.astype(np.float64)
    if start is None:
        start = ctx - length
    for cb in range(0, length, 4):
        pos0 = start + cb
        slots = []
        for i in range(4):
            if cb + i < length:
                slots.append((cb + i, start + cb + i, True))
            else:
                slots.append((cb, pos0, False))
        pos_last = max(p for _, p, _ in slots)
        wlo0 = max(0, pos0 - 1023)
        n_keys = pos_last - wlo0 + 1
        s_eff = min((pos0 - wlo0 + 1 + 7) // 8, splits)
        chunk = (n_keys + s_eff - 1) // s_eff
        for sp in range(s_eff):
            st = min(sp * chunk, n_keys)
            en = min(st + chunk, n_keys)
            if en <= st:
                for tok, _, stored in slots:
                    if stored:
                        row = first + tok
                        pm[row, :, sp] = NEG
                        pl[row, :, sp] = 0.0
                        po[row, :, sp, :, :] = 0.0
                continue
            keys = list(range(wlo0 + st, wlo0 + en))
            ka = np.array(keys)
            K = np.stack([kget(kp) for kp in keys])
            V = np.stack([vget(kp) for kp in keys])
            for tok, pos_i, stored in slots:
                if not stored:
                    continue
                row = first + tok
                wlo_i = max(0, pos_i - 1023)
                sel = (ka >= wlo_i) & (ka <= pos_i)
                if not sel.any():
                    pm[row, :, sp] = NEG
                    pl[row, :, sp] = 0.0
                    po[row, :, sp, :, :] = 0.0
                    continue
                ks = K[sel]
                vs = V[sel]
                kp = ka[sel]
                dist = pos_i - kp
                qv = q64[row].reshape(8, 3, 128)
                ks_r = ks.reshape(-1, 8, 128)
                s = np.einsum('khd,mkd->khm', qv, ks_r)
                bias24 = np.zeros((24, len(kp)))
                near = dist < 1024
                if near.any():
                    rb_sel = rb64[np.clip(dist[near], 0, 1023)]
                    bias24[:, near] = r64[row].reshape(24, 16) @ rb_sel.T
                sc = s + bias24.reshape(8, 3, -1)
                m = sc.max(2)
                e = np.exp(sc - m[..., None])
                l = e.sum(2)
                a = np.einsum('khm,mkd->khd', e, vs.reshape(-1, 8, 128))
                pm[row, :, sp] = m.reshape(24)
                pl[row, :, sp] = l.reshape(24)
                po[row, :, sp, :, :] = a.reshape(24, 128).reshape(24, 32, 4)
        # scf.if %sp_active else-branch (both kernel variants): sp >= s_eff
        # gets an explicit (-inf, 0, 0) store for each REAL slot.
        for sp in range(s_eff, splits):
            for tok, _, stored in slots:
                if stored:
                    row = first + tok
                    pm[row, :, sp] = NEG
                    pl[row, :, sp] = 0.0
                    po[row, :, sp, :, :] = 0.0
    return pm, pl, po


def save(path, a):
    np.save(path, a)
    print(f"  {path} {a.shape} {a.dtype}", flush=True)


def main():
    if len(sys.argv) not in (4, 5, 6):
        raise SystemExit(__doc__.rsplit("\n", 4)[-2].strip())
    outdir, ctx, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) == 5 else 930000 + C
    program = os.environ.get("C2_PROGRAM", "").strip() or (sys.argv[5] if len(sys.argv) == 6 else "")
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Ring: row s holds key kp = ctx-1039+s (fixtures25 construction).
    kr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    vr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    ring = np.zeros((2, 1040, 1024), dtype=np.float16)
    for s in range(1040):
        kp = ctx - 1039 + s
        ring[0, kp % 1040] = kr[s]
        ring[1, kp % 1040] = vr[s]
    save(f"{outdir}/swa_{ctx}_arena.npy", ring)

    meta = np.zeros(14, dtype=np.int32)
    meta[0] = 1
    meta[4] = 16
    meta[5] = ctx - 16
    meta[7] = 0
    meta[8] = 0
    save(f"{outdir}/swa_{ctx}_meta.npy", meta)
    save(f"{outdir}/swa_{ctx}_origins.npy", np.zeros(10, dtype=np.int32))

    q = (6.0 * rng.standard_normal((16, 3072))).astype(np.float32)
    r = (0.3 * rng.standard_normal((16, 384))).astype(np.float32)
    rb = (0.1 * rng.standard_normal((1024, 16))).astype(np.float32)
    save(f"{outdir}/swa_{ctx}_q.npy", q)
    save(f"{outdir}/swa_{ctx}_r.npy", r)
    save(f"{outdir}/rel_bias.npy", rb)

    RK = ring[0].astype(np.float64)
    RV = ring[1].astype(np.float64)
    print(f"  computing swa span ref (ctx={ctx}, C={C}) ...", flush=True)
    pm, pl, po = span_ref(q, r, rb,
                          lambda kp: RK[kp % 1040], lambda kp: RV[kp % 1040],
                          ctx, True, splits=C)
    save(f"{outdir}/swa_{ctx}_pm.npy", pm)
    save(f"{outdir}/swa_{ctx}_pl.npy", pl)
    save(f"{outdir}/swa_{ctx}_po.npy", po)
    # Fixture provenance stamp (RESULTS.md §31): which program these fixtures
    # are valid against; readers refuse a dir with a missing/UNKNOWN/mismatched stamp.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import fixture_program as fpx
    fpx.write_stamp(outdir, program=program or None)
    v = fpx.read_stamp(outdir)[0]
    print(f"PROGRAM.sha256 = {v[:16]}... ({os.path.basename(program) if program else 'UNKNOWN'})", flush=True)
    print(f"done (seed={seed})", flush=True)


if __name__ == "__main__":
    main()
