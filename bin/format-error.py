"""Compare KV storage formats numerically on Inkling's preconditioned distributions.

Model facts: K is norm-clipped so ||K||_2 <= 22.627 with 8 heads x 128 dims per evaluation
(per-element RMS ~= 22.627/32 ~= 0.7); V is RMS-normalised to unit RMS. Both are 8x128 per token.
Formats: e4m3 (what we shipped) vs int8 with per-block scales (llama.cpp q8_0 style, block 32).
Metric: relative error of the attention output softmax(q.k^T/sqrt(d)).v and of the score vector.
"""
import numpy as np

rng = np.random.default_rng(7)
D, H = 128, 8
SEQ = 1024
TRIALS = 40

E4M3_MAX = 448.0

def to_e4m3(x):
    """Round to e4m3 (4 exp, 3 mantissa bits) with saturation, via f16 mantissa truncation emulation."""
    ax = np.abs(x)
    ax = np.minimum(ax, E4M3_MAX)
    # exponent of each value; e4m3 has 3 mantissa bits -> step = 2^(e-3)
    e = np.floor(np.log2(np.maximum(ax, 2.0 ** -9)))
    step = 2.0 ** (e - 3)
    q = np.round(ax / step) * step           # round-to-nearest
    q = np.where(ax < 2.0 ** -9, 0.0, q)     # underflow to zero (subnormal floor ignored)
    return np.sign(x) * np.minimum(q, E4M3_MAX)

def to_int8_block(x, block=32):
    """Symmetric int8 with per-block scales (q8_0 style)."""
    flat = x.reshape(-1)
    out = np.empty_like(flat)
    for i in range(0, flat.size, block):
        blk = flat[i:i + block]
        amax = np.max(np.abs(blk)) or 1e-12
        scale = amax / 127.0
        q = np.clip(np.round(blk / scale), -127, 127) * scale
        out[i:i + block] = q
    return out.reshape(x.shape)

def make_kv():
    k = rng.standard_normal((SEQ, H, D))
    # apply the store's norm clip: ||k_head||_2 <= 22.627
    norm = np.linalg.norm(k, axis=-1, keepdims=True)
    k = k * np.minimum(22.627 / np.maximum(norm, 1e-9), 1.0)
    v = rng.standard_normal((SEQ, H, D))
    v = v / np.sqrt(np.mean(v ** 2, axis=-1, keepdims=True))   # unit RMS per head-slice
    return k, v

def attention(q, k, v):
    scores = np.einsum("hd,thd->ht", q, k) / np.sqrt(D)
    scores = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=-1, keepdims=True)
    return scores, np.einsum("ht,thd->hd", p, v)

rows = []
for t in range(TRIALS):
    k, v = make_kv()
    q = rng.standard_normal((H, D))
    s_ref, o_ref = attention(q, k, v)
    for name, fk, fv in (("e4m3", to_e4m3, to_e4m3), ("int8-blk32", to_int8_block, to_int8_block)):
        s, o = attention(q, fk(k), fv(v))
        rows.append((name,
                     np.linalg.norm(o - o_ref) / np.linalg.norm(o_ref),
                     np.max(np.abs(o - o_ref)),
                     np.max(np.abs(s - s_ref)),
                     np.mean(np.abs(s - s_ref))))

import collections
agg = collections.defaultdict(list)
for name, rel, mx, smx, smean in rows:
    agg[name].append((rel, mx, smx, smean))
print(f"{'format':11s} {'rel L2 of output':>17s} {'max abs out':>12s} {'max abs score':>14s} {'mean abs score':>15s}")
for name, vals in agg.items():
    a = np.array(vals)
    print(f"{name:11s} {a[:,0].mean():17.3e} {a[:,1].mean():12.3e} {a[:,2].mean():14.3e} {a[:,3].mean():15.3e}")
print("\nratio e4m3 / int8-blk32 (relative L2 of attention output):")
a = np.array(agg["e4m3"]); b = np.array(agg["int8-blk32"])
print(f"  {(a[:,0].mean() / b[:,0].mean()):.1f}x coarser")
