#!/usr/bin/env python3
"""C2 fixtures: inputs and f16 references for the Flash2 per-kernel instrument.

Run on [gpu-host] (numpy, CPU-only):  python3 fixtures.py [user-home]/c2/fixtures

Shapes (all row 0, layer 0, global attention, identity page map, pool == depth):
  decode  : 16 tokens at the tail of depth D          (the production 16-token decode tile)
  prefill : 2048 tokens at the tail of depth D        (aligned prefill: the ts2 list does the work)
  partial : 32 tokens = two 16-token runs at ctx-2001..ctx-1986 (off 15) and
            ctx-1001..ctx-986 (off 7); ts2 list empty; partial list = the four head/tail
            blocks, entries [0,1,16,25]

Depths: decode/prefill sweep 8192, 32768, 65536, 98304, 131072, 184000; partial 2048, 8192, 32768.

The KV arena (layer 0: K plane then V plane, (2, D, 8*128) f16) is generated once per depth and
shared by the decode and prefill shapes at that depth. origins: 40-byte row record (word 4 =
map origin 40) then the identity page map, matching g_kv_offset.

Reference semantics (from the kernel sources, tools/kernels/g_ink_attention_flash2_*.loom):
  out[t, h, d] = sigmoid(gate[t, h, d]) * o_h(t) / l(t, h)
  o, l are the online-softmax accumulators over keys key_low=0 .. pos_t, initialised
  m = sinks[t, h], l = 1.0, o = 0 (the l=1 is the sink's contribution).
  scores  = (f16(q[t, h]) . K[p, kv]) / sqrt(128)  with kv = h // 3
  bias    = dot(r[t, h], rel_bias[pos_t - p])  for 0 <= pos_t - p < 1024, else 0
  masked keys are -3.0e38 (the kernel's constant), softmax via expf in f32 on device.
The reference evaluates the identical recurrence in float64 on the f16-round-tripped Q, which
matches the device f32 arithmetic to well inside the 4e-3..8e-3 tolerances; the only device
roundings not emulated are the P -> f16 truncation before the PV mma (bounded ~5e-4 * ||V||)
and the fast expf (<= 2 ulp).
"""
import os
import sys

import numpy as np

D = 128                 # head dim
QH, KVH = 24, 8         # 24 query heads, 8 KV heads (GQA 3:1, head = kv*3 + wave)
QD = QH * D             # 3072
RD = QH * 16            # 384 (16-dim relative-bias vector per head)
SCALE = 1.0 / np.sqrt(D)  # 0.08838834764831843 (the kernel's %scale)
NEG_BIG = -3.0e38       # the kernel's masked-score constant

DEPTHS = [8192, 32768, 65536, 98304, 131072, 184000]
PREFILL_DEPTHS = [2048] + DEPTHS   # 2048 = the diagonal-only correctness shape
PARTIAL_DEPTHS = [2048, 8192, 32768]
DECODE_REF = [8192, 8208, 184000]   # 8208 exercises the first_slot owner path (pos_a % 32 == 0)
PREFILL_REF = [2048, 8192]
PARTIAL_REF = [2048]
SINK_DOMINATES = 8208               # decode depth whose sinks are +300 (l stays 1, out -> 0)


def save(out, name, arr):
    np.save(os.path.join(out, name + ".npy"), arr)


def kv_arena(ctx, rng):
    kk = rng.uniform(-1, 1, (ctx, KVH * D)).astype(np.float16)
    vv = rng.uniform(-1, 1, (ctx, KVH * D)).astype(np.float16)
    return np.ascontiguousarray(np.concatenate([kk, vv]).reshape(-1))  # (2*ctx*1024,) f16 flat


def origins(ctx):
    blocks = (ctx + 15) // 16
    orig = np.zeros(10 + blocks, np.int32)
    orig[8] = 40  # row record word 4 (bytes 32..39): page-map origin
    orig[10:10 + blocks] = np.arange(blocks, dtype=np.int32)
    return orig


def decode_inputs(ctx, rng):
    t = 16
    info = np.zeros((t, 4), np.int32)
    info[:, 1] = ctx - t + np.arange(t)
    info[:, 2] = 1
    tiles = np.zeros(t, np.int32)
    tiles[0] = 1
    tiles[1] = 0
    return info, tiles


def prefill_inputs(ctx, rng):
    t = 2048
    info = np.zeros((t, 4), np.int32)
    info[:, 1] = ctx - t + np.arange(t)
    info[:, 2] = 1
    tiles = np.zeros(t, np.int32)
    tiles[0] = t // 16
    tiles[1:1 + t // 16] = 16 * np.arange(t // 16)
    return info, tiles


def partial_inputs(ctx, rng):
    t = 32
    info = np.zeros((t, 4), np.int32)
    # two unaligned 16-token runs near the tail of the context, for every ctx multiple of 16:
    #   run A at ctx-2001 (off 15 mod 16): head block 1 live (token 0), tail block 15 live (1..15)
    #   run B at ctx-1001 (off 7 mod 16):  head block 9 live (tokens 16..24), tail 7 live (25..31)
    # so both runs always straddle two 16-blocks and the key ranges scale with depth.
    info[:16, 1] = ctx - 2001 + np.arange(16)
    info[16:, 1] = ctx - 1001 + np.arange(16)
    info[:, 2] = 1
    tiles = np.zeros(t, np.int32)
    # ts2 section: no fully-covered aligned tile in a run -> count 0.
    # partial section at offset t//2 = 16: count, then first live token of each head/tail block
    # in token order: 0 and 1 for run A, 16 and 25 for run B.
    tiles[16] = 4
    tiles[17:21] = np.array([0, 1, 16, 25], np.int32)
    return info, tiles


def small_inputs(info, rng, sink_mode="normal"):
    t = info.shape[0]
    pos = info[:, 1]
    q = (6.0 * rng.standard_normal((t, QH, D))).astype(np.float32)      # sharp scores (q_scale 6)
    r = (0.3 * rng.standard_normal((t, QH, 16))).astype(np.float32)
    gate = rng.standard_normal((t, QH, D)).astype(np.float32)
    if sink_mode == "dominates":
        sinks = np.full((t, QH), 300.0, np.float32)
    else:
        sinks = rng.uniform(-1.0, 1.0, (t, QH)).astype(np.float32)
    return q, r, gate, sinks, pos


def reference(q, r, rb, sinks, gate, arena, ctx, pos):
    """Float64 evaluation of the kernel's online-softmax recurrence, f16-round-tripped Q."""
    t = q.shape[0]
    kk = arena[:ctx * KVH * D].reshape(ctx, KVH, D).astype(np.float64)
    vv = arena[ctx * KVH * D:].reshape(ctx, KVH, D).astype(np.float64)
    qd = q.reshape(t, QH, D).astype(np.float16).astype(np.float64)
    rd = r.reshape(t, QH, 16).astype(np.float64)
    sk = sinks.reshape(t, QH).astype(np.float64)
    gd = gate.reshape(t, QH, D).astype(np.float64)
    out = np.zeros((t, QH, D), np.float64)
    ckey = 4096
    cch = 256
    for h in range(QH):
        kv = h // 3
        kk_h = kk[:, kv]
        vv_h = vv[:, kv]
        for s in range(0, t, cch):
            e = min(s + cch, t)
            p = pos[s:e, None]
            m = sk[s:e, h].copy()[:, None]
            l = np.ones((e - s, 1))
            o = np.zeros((e - s, D))
            for kc in range(0, ctx, ckey):
                je = min(kc + ckey, ctx)
                jc = np.arange(kc, je)
                sc = (qd[s:e, h] @ kk_h[kc:je].T) * SCALE
                dist = p - jc
                sel = (dist >= 0) & (dist < 1024)
                if sel.any():
                    rbi = np.where(sel, dist, 0)
                    bias = np.einsum("cd,ckd->ck", rd[s:e, h], rb[rbi])
                    # the kernel adds the rel-bias only for 0 <= dist < 1024, else 0
                    sc = sc + np.where(sel, bias, 0.0)
                sc = np.where(jc[None, :] <= p, sc, NEG_BIG)
                m_new = np.maximum(m, sc.max(axis=1, keepdims=True))
                alpha = np.exp(m - m_new)
                ec = np.exp(sc - m_new)
                l = l * alpha + ec.sum(axis=1, keepdims=True)
                o = o * alpha + ec @ vv_h[kc:je]
                m = m_new
            out[s:e, h] = (o / l) * (1.0 / (1.0 + np.exp(-gd[s:e, h])))
    return out.astype(np.float32)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20260212)

    rb = (0.1 * rng.standard_normal((1024, 16))).astype(np.float32)
    save(out, "rel_bias", rb)

    arenas = {}

    def arena(ctx):
        if ctx not in arenas:
            print(f"arena depth {ctx} ...", flush=True)
            a = kv_arena(ctx, rng)
            save(out, f"kv{ctx}_arena", a)
            save(out, f"kv{ctx}_orig", origins(ctx))
            arenas[ctx] = a
        return arenas[ctx]

    for ctx in sorted(set(DEPTHS) | set(DECODE_REF)):
        a = arena(ctx)
        # decode
        info, tiles = decode_inputs(ctx, rng)
        q, r, gate, sinks, pos = small_inputs(
            info, rng, "dominates" if ctx == SINK_DOMINATES else "normal")
        save(out, f"dec{ctx}_info", info); save(out, f"dec{ctx}_tiles", tiles)
        save(out, f"dec{ctx}_q", q.reshape(16, QD)); save(out, f"dec{ctx}_r", r.reshape(16, RD))
        save(out, f"dec{ctx}_gate", gate.reshape(16, QD)); save(out, f"dec{ctx}_sinks", sinks)
        if ctx in DECODE_REF:
            print(f"reference dec{ctx} ...", flush=True)
            save(out, f"dec{ctx}_ref", reference(q, r, rb, sinks, gate, a, ctx, pos).reshape(16, QD))

    for ctx in PREFILL_DEPTHS:
        a = arena(ctx)
        # prefill
        info, tiles = prefill_inputs(ctx, rng)
        q, r, gate, sinks, pos = small_inputs(info, rng)
        tag = f"pre{ctx}"
        save(out, f"{tag}_info", info); save(out, f"{tag}_tiles", tiles)
        save(out, f"{tag}_q", q.reshape(2048, QD)); save(out, f"{tag}_r", r.reshape(2048, RD))
        save(out, f"{tag}_gate", gate.reshape(2048, QD)); save(out, f"{tag}_sinks", sinks)
        if ctx in PREFILL_REF:
            print(f"reference {tag} ...", flush=True)
            save(out, f"{tag}_ref", reference(q, r, rb, sinks, gate, a, ctx, pos).reshape(2048, QD))

    for ctx in PARTIAL_DEPTHS:
        a = arena(ctx)
        info, tiles = partial_inputs(ctx, rng)
        q, r, gate, sinks, pos = small_inputs(info, rng)
        tag = f"par{ctx}"
        save(out, f"{tag}_info", info); save(out, f"{tag}_tiles", tiles)
        save(out, f"{tag}_q", q.reshape(32, QD)); save(out, f"{tag}_r", r.reshape(32, RD))
        save(out, f"{tag}_gate", gate.reshape(32, QD)); save(out, f"{tag}_sinks", sinks)
        if ctx in PARTIAL_REF:
            print(f"reference {tag} ...", flush=True)
            save(out, f"{tag}_ref", reference(q, r, rb, sinks, gate, a, ctx, pos).reshape(32, QD))

    print("fixtures done:", out)


if __name__ == "__main__":
    main()
