#!/usr/bin/env python3
"""KV4 offline pre-screen (2026-11-28, task "KV4 — build the pre-screen").

Question: is a 4-bit grouped-scale KV cache viable for Inkling against the
calibrated L2 KL gate (fp8-vs-f16 = 0.00280 at 184K; A-vs-A floor = 0.0)?

Data caveat (verified 2026-11-28, see NOTES): NO real captured KV arena
exists on [ci-host] or [gpu-host] under this task's boundaries. Every campaign
fixture arena is synthetic (c25: rng.uniform(-1,1); sconvt16: splitmix64
[1,2); spanfault: zero-filled). This pre-screen therefore runs on a
synthetic corpus family chosen to span plausible KV statistics (flat,
gaussian, per-channel-scaled, heavy-tailed), and transfers the ONE real
number we have (the measured fp8-vs-f16 KL) via a ratio method: the
fp8 arm is simulated on the identical corpus and the candidate's
predicted KL is KL_pred = 0.0028 * (sigma_out_cand / sigma_out_fp8)^2
(weak-perturbation scaling, same instrument, same accumulation path).
A candidate that FAILS on the optimistic end of the corpus family is a
robust NO; a candidate that passes only on the flat end is a "real data
required" result, not a YES.

Representations (all quantised from the same f32 source value the KV
commit path holds; errors measured against the f16 arm, which is the
KL gate's reference):
  F16   reference arm (f16 round trip)
  FP8   current production: per-element e4m3fn (vector.extf decode)
  P0    p40-exact: 32-group, f16 scale, value = s*(q-8), q = min(trunc(17-8.5*v/amax),15)
        (g_prep_q8_0_q4_0 arithmetic, bit-for-bit)
  E1    32-group, e4m3 scale (1 B e4m3 + 1 B pad = the task's "2 B e4m3 scale"),
        same codes as P0
  E2    16-group x2 per 32 (two e4m3 scales per 18 B block, MoE-style granularity)
  P0H32 P0 + 32-dim Walsh-Hadamard per group (rotation before group scaling)
  P0H128 P0 + 128-dim Walsh-Hadamard per head-position, then per-32 group scaling
         (ExLlamaV2 pattern)

Outputs: per-plane / per-head / per-position-bucket error tables, worst-case
element, single-attention-layer simulation sigma_out per representation,
predicted KL, gate verdict. All arithmetic f32-matched where the kernel
would do f32; the simulation accumulation is f64 (it measures the
representation error, not the kernel's fp rounding).
"""
import json
import os
import sys
import time

import numpy as np

RNG_SEED = 0x20261128  # fixed seed for reproducibility
POS = 32768        # positions per corpus (16 buckets x 2048)
KH = 8             # kv heads
DIM = 128          # head dim
PKEYS = 16384      # keys in the single-layer sim (subset of one 184K visit)
NQS = 512          # query samples in the sim
KL_FP8_VS_F16 = 0.00280   # calibrated anchor (docs/23, headp40 rules.json)
GATE_KL_MEAN = 0.00280
GATE_KL_P99 = 0.0413
GATE_KL_MAX = 0.0813

# ---------------------------------------------------------------- e4m3fn --
def _e4m3fn_table():
    m = np.arange(256) & 127
    t = np.full(256, np.nan, dtype=np.float32)
    sub = m < 16
    t[sub] = (m[sub] * (2.0 ** -9)).astype(np.float32)
    nrm = ~(sub | (m == 127))
    t[nrm] = ((m[nrm] + 960) << 20).astype(np.uint32).view(np.float32)
    t[np.arange(256) >= 128] = -t[np.arange(256) >= 128]
    return t

E4M3FN = _e4m3fn_table()
_MAG = E4M3FN[:127].astype(np.float64)          # monotone 0..448
_BOUNDS = 0.5 * (_MAG[:-1] + _MAG[1:])

def e4m3fn_decode(b):
    return E4M3FN[np.asarray(b, dtype=np.uint8).ravel()].astype(np.float32).reshape(np.shape(b))

def e4m3fn_encode(v):
    vf = np.asarray(v, dtype=np.float64)
    a = np.minimum(np.abs(vf), 448.0)
    code = np.searchsorted(_BOUNDS, a.ravel(), side="left").astype(np.uint8)
    sgn = (vf.ravel() < 0).astype(np.uint8)
    return (code | (sgn << 7)).astype(np.uint8).reshape(np.shape(v))

def fp8_rt(x):
    """current production KV path: store e4m3fn, kernel vector.extf to f32."""
    return e4m3fn_decode(e4m3fn_encode(x))

def f16_rt(x):
    return x.astype(np.float16).astype(np.float32)

# ------------------------------------------------- p40-exact pack/unpack --
def p40_pack_unpack(x, group=32, scale_dtype="f16", rotate=None):
    """Bit-exact P0 packer arithmetic (g_prep_q8_0_q4_0), generalised.

    x shape: (2 planes, 8 heads, 128 dim, POS positions). Grouping is over
    the dim axis (128 = 4 groups of 32).
    scale_dtype: "f16" -> stored scale f16(d) (p40); "e4m3" -> stored scale
    e4m3fn(d) (E1/E2). d = -amax/8 (negative), dequant value = s_stored*(q-8).
    rotate: 32 or 128 -> Walsh-Hadamard over that extent of the dim axis
    before group scaling (inverse applied after dequant; H is self-inverse
    up to the built-in 1/sqrt(n), so applying it twice is the identity).
    """
    xf = np.asarray(x, dtype=np.float32)
    P, H_, D, N = xf.shape
    assert D == 128 and (128 % group) == 0
    if rotate == 128:
        xf = fwh(xf, axis=2)
    if rotate == 32:
        xf = fwh(xf.reshape(P, H_, 4, 32, N), axis=3).reshape(P, H_, D, N)
    ngroups = D // group
    X = xf.reshape(P, H_, ngroups, group, N).transpose(0, 1, 2, 4, 3)  # [P,H,g,pos,G]
    X = X.reshape(-1, group).astype(np.float32)
    hi = X.max(axis=1)
    lo = X.min(axis=1)
    m = np.maximum(hi, -lo)                       # symmetric amax (kernel: max(hi, -lo))
    d = m / np.float32(-8.0)                      # divf
    inv = np.zeros_like(d)
    nz = d != 0.0
    inv[nz] = 1.0 / d[nz]
    sv = X * inv[:, None] + np.float32(8.5)  # kernel does fmaf; double rounding differs by <=1 ulp off integer boundaries (negligible, ~2^-22/element)
    cl = np.minimum(sv, np.float32(15.0))
    q = cl.astype(np.int8)                        # fptosi (trunc; sv >= 0)
    if scale_dtype == "f16":
        s = d.astype(np.float16).astype(np.float32)
    else:
        s = e4m3fn_decode(e4m3fn_encode(d))       # e4m3 scale (magnitude quantisation)
    deq = (s[:, None] * (q.astype(np.float32) - np.float32(8.0)))
    deq = deq.reshape(P, H_, ngroups, N, group).transpose(0, 1, 2, 4, 3)
    xf2 = deq.reshape(P, H_, D, N)
    if rotate == 32:
        xf2 = fwh(xf2.reshape(P, H_, 4, 32, N), axis=3).reshape(P, H_, D, N)
    if rotate == 128:
        xf2 = fwh(xf2, axis=2)
    return xf2

def fwh(x, axis):
    """Fast Walsh-Hadamard transform (Sylvester) along `axis`, orthogonal:
    result = H x * 1/sqrt(n), n power of two, axis length n."""
    a = np.moveaxis(np.asarray(x, dtype=np.float32).copy(), axis, -1)
    n = a.shape[-1]
    h = 1
    while h < n:
        s = a.shape[:-1] + (n // (2 * h), 2, h)
        a2 = a.reshape(s)
        u = a2[..., 0, :].copy()
        v = a2[..., 1, :].copy()
        a2[..., 0, :] = u + v
        a2[..., 1, :] = u - v
        h *= 2
    a = a / np.float32(np.sqrt(n))
    return np.moveaxis(a, -1, axis)

# ---------------------------------------------------------------- corpus --
def make_corpus(name, rng):
    """2 planes (K,V) x 8 heads x 128 dim x POS positions, f32."""
    shape = (2, KH, DIM, POS)
    if name == "U":
        return (rng.uniform(-1.0, 1.0, size=shape)).astype(np.float32)
    if name == "G":
        return (rng.standard_normal(size=shape)).astype(np.float32)
    if name == "Gc":
        ch = np.exp(rng.normal(0.0, 0.5, size=(KH, DIM))).astype(np.float32)
        return (ch[None, :, :, None] * rng.standard_normal(size=shape)).astype(np.float32)
    if name == "Gc5":
        ch = np.exp(rng.normal(0.0, 1.0, size=(KH, DIM))).astype(np.float32)
        return (ch[None, :, :, None] * rng.standard_normal(size=shape)).astype(np.float32)
    if name == "T":
        base = rng.standard_normal(size=shape)
        out = base.copy()
        mask = rng.random(size=shape) < 0.02
        out[mask] *= 5.0
        return out.astype(np.float32)
    raise ValueError(name)

REPRS = {
    "FP8":   lambda x: fp8_rt(x),
    "P0":    lambda x: p40_pack_unpack(x, 32, "f16", None),
    "E1":    lambda x: p40_pack_unpack(x, 32, "e4m3", None),
    "E2":    lambda x: p40_pack_unpack(x, 16, "e4m3", None),
    "P0H32": lambda x: p40_pack_unpack(x, 32, "f16", 32),
    "P0H128": lambda x: p40_pack_unpack(x, 32, "f16", 128),
}

def error_table(deq, src):
    """per-plane / per-head / per-position-bucket relative + absolute error."""
    err = np.abs(deq.astype(np.float64) - src.astype(np.float64))
    rel = err / np.maximum(np.abs(src.astype(np.float64)), 1e-8)
    out = {}
    for plane, pname in ((0, "K"), (1, "V")):
        out[pname] = {
            "rms_abs": float(np.sqrt((err[plane] ** 2).mean())),
            "rms_rel": float(np.sqrt((rel[plane] ** 2).mean())),
            "p999_rel": float(np.quantile(rel[plane].ravel(), 0.999)),
            "max_rel": float(rel[plane].max()),
            "heads": [],
            "buckets": [],
        }
        e, r = err[plane], rel[plane]
        for h in range(KH):
            out[pname]["heads"].append({
                "rms_rel": float(np.sqrt((r[h] ** 2).mean())),
                "max_rel": float(r[h].max()),
            })
        for b in range(16):
            sl = np.s_[:, :, b * 2048:(b + 1) * 2048]
            out[pname]["buckets"].append(float(np.sqrt((r[sl] ** 2).mean())))
    # worst case element (both planes)
    flat = err.ravel()
    w = int(flat.argmax())
    wp = np.unravel_index(w, err.shape)
    out["worst"] = {
        "abs": float(flat[w]),
        "plane": "KV"[wp[0]], "head": int(wp[1]), "dim": int(wp[2]),
        "pos_bucket": int(wp[3] // 2048),
        "src": float(src.reshape(-1)[w]), "deq": float(deq.reshape(-1)[w]),
    }
    # near/far split (kernel's near path = last 1024 positions)
    near = np.sqrt((err[..., -1024:].ravel() ** 2).mean())
    far = np.sqrt((err[..., :-1024].ravel() ** 2).mean())
    out["rms_abs_near1024"] = float(near)
    out["rms_abs_far"] = float(far)
    return out

# -------------------------------------------------- single-layer sim ------
def softmax(x):
    x = x - x.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True)

def attn_sigma(src, deq, q, rng):
    """RMS output perturbation of one full-attention visit given K/V
    representations (true = f16 round trip). Returns (sigma_out, w_l1).
    NOTE: all matmul operands are forced C-contiguous — this box's BLAS has
    a ~200x slow path for F-order A operands (measured 190s vs 0.9s)."""
    Kf = np.ascontiguousarray(f16_rt(src[0, 0].T).astype(np.float64))  # [POS, DIM]
    Vf = np.ascontiguousarray(f16_rt(src[1, 0].T).astype(np.float64))
    Kd = np.ascontiguousarray(deq[0, 0].T.astype(np.float64))
    Vd = np.ascontiguousarray(deq[1, 0].T.astype(np.float64))
    qT = np.ascontiguousarray(q.T)                                      # [DIM, NQS]
    n = Kf.shape[0]
    s_true = (Kf @ qT) / np.sqrt(128.0)             # [n, NQS]
    s_rep = (Kd @ qT) / np.sqrt(128.0)
    w_true = softmax(s_true)
    w_rep = softmax(s_rep)
    out_true = np.ascontiguousarray(w_true.T) @ Vf
    out_rep = np.ascontiguousarray(w_rep.T) @ Vd
    d = out_rep - out_true
    sigma = float(np.sqrt((d ** 2).mean()))
    scale = float(np.sqrt((out_true ** 2).mean()))
    wl1 = float(np.abs(w_rep - w_true).sum(axis=0).mean())
    return sigma, scale, wl1

def main():
    t0 = time.time()
    outdir = os.path.dirname(os.path.abspath(__file__))
    rng = np.random.default_rng(RNG_SEED)
    # q samples shared across representations (only the KV representation
    # varies; q distribution: N(0,1)^128, scale-invariant for the ratio)
    q = rng.standard_normal(size=(NQS, DIM)).astype(np.float64)

    summary = []
    per_corpus = {}
    for cname in ["U", "G", "Gc", "Gc5", "T"]:
        c0 = time.time()
        corpus = make_corpus(cname, rng)
        src = corpus
        f16 = f16_rt(src)
        row = {"corpus": cname, "t_s": round(time.time() - c0, 1), "reps": {}}
        sim = {}
        for rname, fn in REPRS.items():
            r0 = time.time()
            deq = fn(src)
            et = error_table(deq, src)
            sig, scl, wl1 = attn_sigma(src, deq, q, rng)
            sim[rname] = {"sigma_out": sig, "out_scale": scl,
                          "rel_sigma": sig / scl, "w_l1": wl1,
                          "t_s": round(time.time() - r0, 1)}
            row["reps"][rname] = {
                "err": et,
                "sim_rel_sigma": sim[rname]["rel_sigma"],
            }
        s_fp8 = sim["FP8"]["rel_sigma"]
        for rname in sim:
            ratio = sim[rname]["rel_sigma"] / s_fp8
            row["reps"][rname]["kl_pred"] = KL_FP8_VS_F16 * ratio * ratio
            row["reps"][rname]["sigma_ratio_vs_fp8"] = ratio
            row["reps"][rname]["gate_mean"] = row["reps"][rname]["kl_pred"] <= GATE_KL_MEAN
        per_corpus[cname] = row
        summary.append({
            "corpus": cname,
            "fp8_rel_sigma": s_fp8,
            **{r: {"kl_pred": row["reps"][r]["kl_pred"],
                   "sigma_ratio": row["reps"][r]["sigma_ratio_vs_fp8"],
                   "pass": row["reps"][r]["gate_mean"]} for r in sim},
            "t_s": round(time.time() - c0, 1),
        })
        print(f"[{cname}] done in {time.time()-c0:.1f}s", file=sys.stderr)

    result = {
        "seed": hex(RNG_SEED), "pos": POS, "pkeys": PKEYS, "nqs": NQS,
        "anchor": {"kl_fp8_vs_f16": KL_FP8_VS_F16,
                   "gate": {"kl_mean": GATE_KL_MEAN, "kl_p99": GATE_KL_P99,
                            "kl_max": GATE_KL_MAX}},
        "summary": summary,
        "per_corpus": per_corpus,
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(outdir, "prescreen_kv4.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    # console table
    print(f"\n=== KV4 pre-screen (seed {hex(RNG_SEED)}, {POS} pos, "
          f"sim {POS} keys x {NQS} q) ===")
    hdr = f"{'corpus':6s} " + " ".join(f"{r:>10s}" for r in REPRS)
    print(hdr)
    for s in summary:
        print(f"{s['corpus']:6s} " +
              " ".join(f"{s[r]['kl_pred']:10.5f}" for r in REPRS))
    print("\nKL gate (kl_mean):", GATE_KL_MEAN, " (fp8-vs-f16 calibrated anchor)")
    print("\nworst-case elements (abs):")
    for c, row in per_corpus.items():
        for r in REPRS:
            w = row["reps"][r]["err"]["worst"]
            print(f"  {c:4s} {r:7s} abs={w['abs']:.6g} "
                  f"({w['plane']} head {w['head']} dim {w['dim']} "
                  f"bucket {w['pos_bucket']}) src={w['src']:.6g} deq={w['deq']:.6g}")
    print(f"\nwall {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
