#!/usr/bin/env python3
"""C2.5 fixture generator (runs on [gpu-host] at [user-home]/c25).

Fixtures + f64 references for the t=16 decode-path kernels of llm.new.loom:
  A. g_ink_attn_split_span      full-attention span  (grid 1x8x64, 96 lanes)
  B. g_ink_attn_split_swa_span  SWA ring span        (ring 1040 x 2048 B x 2 planes)
  C. g_ink_attn_combine         combine + q8 out     (sliding 0 and 1)
  D. q8 GEMMs t16: k2304 n in {384,1024,3072}, pair k2304, k3072 n=2304
  E. f32 GEMMs t4: router n=128 k2304, ctrl n=64 k4608
  F. MoE nvfp4: gu k2304 (128 experts), dn k1152, topk, combine
  G. head GEMM (vocab 200058 padded 200064)
  H. g_quant_q8 (16x2304, 128x1152)

Decoded kernel facts this file relies on (see work/llm.new.loom):
  * codebook = [0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12] (16 i8 entries)
  * e4m3 decode (g_ue4m3_to_f32): x = b & 127; x<8 -> x*2^-10; x==127 -> 0;
    else f32 bits ((x+952) << 20).
  * nvfp4 weight row: superblock = 36 B = 4 e4m3 scale bytes + 32 code bytes.
    Sub s (0..K/16-1): blk = s//4, sub = s%4; scale = row[36*blk + sub];
    8 code bytes at row[36*blk + 4 + 8*sub]; byte j low nibble -> k 16s+2j,
    high nibble -> k 16s+2j+1. gu row = 2304 values (144 subs, 1296 B),
    dn row = 1152 values (72 subs, 648 B).
  * gu expert = 2304 rows x 1296 B (rows 0..1151 gate, 1152..2303 up);
    dn expert = 2304 rows x 648 B.
  * q8 row: 34 B x groups (f16 scale + 32 i8) for w; x buffer = i8 codes
    (rows*width) then f32 meta [rows, groups, 2] (d16, qsum).
  * span kernels: q [t,24,32,4] f32 (lane owns dims 4l..4l+3 of head's 128),
    r [t,24,16] f32, rel_bias [1024,16] f32, hd = 3*kh + wave (24 q heads,
    8 kv heads), score = q.k/128^0.5 + r.rb[dist] for dist < 1024,
    pm/pl [t,24,64] f32, po [t,24,64,32,4] f32 (128 v-dims of kv head kh).
    Full: keys [0, pos+1], s_eff = min(ceil((pos0+1)/8), 64),
    chunk = (n_keys + s_eff - 1)//s_eff, n_keys = pos_last+1, pos0 = group head.
    SWA: keys [wlo0, pos_last], wlo_i = max(0, pos_i-1023) per-token mask,
    s_eff = 64 (window 1024 -> s_need 129 -> 64), ring slot = kp % 1040.
  * combine: mx = max(sink, pm[0:s_eff]); d = exp(sink-mx) + sum pl*e;
    a = sum po*e; att = a/d; res = att * sigmoid(gate); s_eff = min(ceil(nk/8),64),
    nk = pos - w_low + 1, w_low = sliding ? pos-1023 : 0 (clamped >= 0).
    Out: codes [16,96,8] i32 (4 x i8 LE packed; group g = hd*4+g4 covers
    32 dims d = g4*32 + sub_l*4..+3), then meta [16,96,2] f32 (d16, qsum).
  * topk: prob = sigmoid(logits); score = prob + bias; 8 rounds argmax
    (tie -> lowest index); winner removed with -3.40282347e+38;
    wts[tok,k] = prob[w]/(total+1e-20) * 8 * dn_scale[w] at round k.
  * head: x row = first + length - 1 = 15; chunks of 128 rows (1563 chunks);
    rows >= vocab (200058) stored as -3.40282347e+38.
  * quant_q8: d = amax/127 (f32 div), code = rint(x/d) (half-even),
    meta = (f16(d), sum(codes)) — all exact f32 ops, bit-exact reference.

usage: python3 fixtures25.py OUTDIR [C2_FIXTURE_DIR] [PROGRAM]

PROGRAM (or C25_PROGRAM) is the program the fixtures are generated for. It is
recorded in OUTDIR/PROGRAM.sha256 (sha256sum format); readers (measure_span.py,
run_c2.sh) refuse a fixture dir whose stamp is missing, UNKNOWN or does not
match the program under test (RESULTS.md §31 gate). Omitting it records
UNKNOWN, which readers refuse for any timing run.
"""
import os
import sys
import numpy as np

OUT = sys.argv[1]
REUSE = sys.argv[2] if len(sys.argv) > 2 else None
# The program these fixtures are generated for (RESULTS.md §31 gate). The
# fixtures encode program geometry (split count, workgroup sizes), so a
# fixture dir is only valid against the program it was generated for; the
# writer records that program's sha256 in OUT/PROGRAM.sha256 and readers
# refuse a dir whose stamp is missing / UNKNOWN / mismatched.
PROGRAM = os.environ.get("C25_PROGRAM", "").strip() \
    or (sys.argv[3] if len(sys.argv) > 3 else "")
os.makedirs(OUT, exist_ok=True)
# C25_DEPTHS=8192,184000 limits the build to the depths you need
SEED = 20260215
T = 16
_D = os.environ.get("C25_DEPTHS", "").strip()
DEPTHS = [int(x) for x in _D.split(",") if x] if _D else [8192, 32768, 54272, 65536, 131072, 184000]
# KV storage dtype for the paged span arena: f16 (llm.orig.loom) or fp8
# (llm.fp8.loom, e4m3fn codes, 1024 B/position/plane). The SWA ring stays f16
# in both programs (the swa kernel is byte-identical and reads an f16 ring).
KV = os.environ.get("C25_KV", "f16").strip().lower()
assert KV in ("f16", "fp8"), KV
# P3: L1-qualification matrix fixtures (positions, layers, paged, multi-span).
# gen_checks25.py carries the same P3 matrix definition; keep the two in sync.
P3 = os.environ.get("C25_P3", "0") == "1"
# Phase-3 split-count sweep: split-K count C of the program under test.
# C=64 is the shipped geometry (byte-identical output); C in {32, 96, 128}
# reshapes ONLY the partial outputs (pm/pl/po) and the s_eff cap - every
# RNG draw, arena, meta and origins file is split-independent and stays
# byte-identical. gen_checks25.py (C25_SPLITS) and make_splits.py (program
# variants) read the same variable.
SPLITS = int(os.environ.get("C25_SPLITS", "64"))
assert SPLITS >= 1, SPLITS
P3_BOUNDARY = {8192: [8191], 184000: [183983, 183984, 183999],
               196608: [196607], 196607: [196606], 100011: [100010]}
# 4-span case starts (depth-relative): first position, second position of
# page 1, penultimate page, last position.
# NOTE (V7 review): this is a MIXED-DEPTH workload - spans 0 and 1 are shallow
# (positions 0 and 16) and only spans 2/3 read the full context. Ratios from
# these cells describe a mixed workload, not four agents at full depth.
# P3_S4DEEP_STARTS / P3_S4DEEPD_STARTS below are the all-deep production shape.
P3_S4_STARTS = lambda ctx: [0, 16, ctx - 17, ctx - 1]
# ---------------------------------------------------------------------------
# All-deep 4-span families (production shape: every agent at full context):
#   s4deep    : all four spans at ctx-1 (four agents all at full depth),
#               identity page map over the base kv arena.
#   s4deepd   : four DISTINCT decode positions inside the final 16-position
#               page [ctx-16, ctx-1]: (ctx-16, ctx-12, ctx-8, ctx-1) -
#               different positions, all deep. Identity map.
#   s4deepp   : s4deep over the PER-ROW paged pool (the s4p arena and maps:
#               each row its own sub-pool + own origins record; values shared
#               across rows). The production 4-session shape.
#   s4deepx   : ROW-ISOLATION. Row s's sub-pool holds K_s/V_s drawn from a
#               per-row side seed (NOT the base values), and rows 0..3 get
#               their own q and r rows (per-row side seed). Oracle row s is
#               computed from row s's data only: a kernel that reads another
#               row's KV (wrong sub-pool, wrong map, identity-map
#               assumption) must fail its oracle. The rel-bias TABLE stays
#               shared: the launch signature carries one rb for all spans (a
#               model parameter in production); per-row bias independence
#               comes from the per-row r rows.
#   s4deepx_swap: NEGATIVE CONTROL. Row 0's and row 1's page maps are swapped
#               relative to their oracles; the oracle MUST fail. If it
#               passes, the isolation is not being tested.
# All draws come from side rng streams (offsets below), never the main
# stream: every pre-existing fixture stays byte-identical.
P3_S4DEEP_STARTS  = lambda ctx: [ctx - 1] * 4
P3_S4DEEPD_STARTS = lambda ctx: [ctx - 16, ctx - 12, ctx - 8, ctx - 1]
S4X_KV_SEED = SEED + 880000    # s4deepx per-row K/V (one stream, per-row draws)
S4X_QR_SEED = SEED + 881000    # s4deepx per-row q/r (stream per row)
S4X_CHK_SEED = SEED + 882000   # s4deepx placement-invariant check keys
SCALE = float(np.float32(0.08838834764831843))   # 1/sqrt(128), f32-exact

rng = np.random.default_rng(SEED)

# ------------------------------------------------------------- e4m3 codec
def _e4m3_table():
    b = np.arange(128, dtype=np.uint32) & 127
    out = np.zeros(128, dtype=np.float64)
    sub = b < 8
    out[sub] = b[sub].astype(np.float64) * (2.0 ** -10)
    nrm = ~(sub | (b == 127))
    out[nrm] = ((b[nrm] + 952) << 20).astype(np.uint32).view(np.float32).astype(np.float64)
    return out

E4M3 = _e4m3_table()

def e4m3_decode(b):
    return E4M3[np.asarray(b, dtype=np.uint8).ravel()].reshape(np.shape(b))

# ---- e4m3fn (OCP) — the decode the FP8 span kernel actually uses -------------
# g_ink_attn_split_span (fp8 program) loads vector<4xf8E4M3> and decodes with
# vector.extf. That is NOT the g_ue4m3_to_f32 helper above (which is the nvfp4
# SCALE path: sign masked, bias 8, code 127 -> 0). vector.extf was calibrated
# empirically on gfx12 (kdec test module, all 256 codes, 2026-11-23): OCP
# e4m3fn — bias 7, subnormal m*2^-9, m == 127 -> NaN, sign = bit 7, max 448.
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

def e4m3fn_decode(b):
    return E4M3FN[np.asarray(b, dtype=np.uint8).ravel()].reshape(np.shape(b))

def e4m3fn_encode(v):
    """Nearest-code e4m3fn quantization of finite values -> int8 bytes.
    Never emits the NaN codes 127/255; |v| > 448 clamps to the max finite.
    (Ties go to the lower code — measure-zero for continuous inputs.)"""
    mag = E4M3FN[:127].astype(np.float64)              # monotone 0 .. 448
    bounds = 0.5 * (mag[:-1] + mag[1:])                # 126 midpoints
    vf = np.asarray(v, dtype=np.float64)
    a = np.minimum(np.abs(vf), 448.0)
    code = np.searchsorted(bounds, a.ravel(), side="left").astype(np.uint8)
    sgn = (vf.ravel() < 0).astype(np.uint8)
    return (code | (sgn << 7)).astype(np.int8).reshape(np.shape(v))

CB = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
              dtype=np.float64)

# ------------------------------------------------------------- nvfp4 codec
def nvfp4_quant_rows(v):
    """v [R, K] f64 -> [R, K//16*36] uint8 (36 B superblocks)."""
    R, K = v.shape
    S = K // 16
    V = v.reshape(R, S, 16)
    s = np.abs(V).max(2) / 12.0
    sb = np.abs(E4M3[None, :] - s[..., None]).argmin(2).astype(np.uint8)   # [R,S]
    sv = E4M3[sb]
    d = np.abs(V[:, :, :, None] - sv[:, :, None, None] * CB[None, None, None, :])  # [R,S,16,16]
    c16 = d.argmin(3).astype(np.uint8)                                              # [R,S,16]
    # Kernel decode (g_nvfp4_values / gu-dn inline): within a 16-value superblock,
    # byte j low nibble = value j, high nibble = value j+8 ("half" scheme).
    lo, hi = c16[:, :, :8], c16[:, :, 8:]
    cb8 = (lo | (hi << 4)).astype(np.uint8)                                 # [R,S,8]
    S4 = S // 4
    out = np.zeros((R, S4, 36), dtype=np.uint8)
    out[:, :, 0:4] = sb.reshape(R, S4, 4)
    out[:, :, 4:] = cb8.reshape(R, S4, 4, 8).reshape(R, S4, 32)
    return out.reshape(R, S4 * 36)

def nvfp4_dequant_rows(rb):
    """[R, S4*36] uint8 -> (codes16 [R,S,16] uint8, raw e4m3 scale bytes [R,S])."""
    R, B = rb.shape
    S4 = B // 36
    blk = rb.reshape(R, S4, 36)
    sb = blk[:, :, 0:4].reshape(R, S4, 4)
    cb8 = blk[:, :, 4:].reshape(R, S4, 4, 8)
    lo, hi = (cb8 & 15).astype(np.uint8), (cb8 >> 4).astype(np.uint8)
    c16 = np.empty((R, S4, 4, 16), dtype=np.uint8)
    c16[:, :, :, :8] = lo.reshape(R, S4, 4, 8)
    c16[:, :, :, 8:] = hi.reshape(R, S4, 4, 8)
    return c16.reshape(R, S4 * 4, 16), sb.reshape(R, S4 * 4).astype(np.uint8)

# ------------------------------------------------------------- q8 quantize
def round_away_f32(x):
    """Exact f32 emulation of loom's vector.roundf on amdgpu (round-half-AWAY):
    t = trunc(x); frac = x - t (f32 sub); |frac| >= 0.5 -> t + sign(x) else t."""
    t = np.trunc(x)
    frac = x - t
    away = np.abs(frac) >= np.float32(0.5)
    return np.where(away, t + np.sign(x).astype(np.float32), t)


def quant_q8(x):
    """x [rows, width] f32 -> (codes i8 [rows,width], meta f32 [rows,groups,2]).
    Exact f32 semantics of g_quant_q8: amax (exact max), d = amax/127 f32 div,
    round-half-AWAY f32, meta = [f16(d)->f32, i32 sum]."""
    rows, width = x.shape
    g = width // 32
    xf = x.astype(np.float32).reshape(rows, g, 32)
    amax = np.abs(xf).max(axis=2)
    d = (amax / np.float32(127.0))
    d32 = np.where(amax == 0, np.float32(1.0), d)
    q = round_away_f32(xf / d32[:, :, None]).astype(np.int8)
    d16 = d.astype(np.float16).astype(np.float32)
    meta = np.stack([d16, q.astype(np.int32).sum(axis=2).astype(np.float32)], axis=2)
    return q.reshape(rows, width), meta

def pack_i8_i32(codes):
    """[rows, width] i8 -> [rows, width//4] i32 (LE-packed 4 bytes)."""
    shp = codes.shape
    u = codes.astype(np.uint8).reshape(shp[0], shp[1] // 4, 4)
    return u.view(np.uint32).reshape(shp[0], shp[1] // 4).view(np.int32)

def wq8_gen(n, k, seed_off):
    """f32 random weight -> (codes i8 [n,k], wsc f16 [n,k//32])."""
    wr = np.random.default_rng(SEED + seed_off)
    wf = (0.5 * wr.standard_normal((n, k))).astype(np.float32)
    b = wf.reshape(n, k // 32, 32)
    amax = np.abs(b).max(2)
    d16 = (amax / np.float32(127.0)).astype(np.float16)
    d32 = d16.astype(np.float32)
    d32 = np.where(d32 == 0, np.float32(1.0), d32)
    q = np.clip(np.rint(b / d32[:, :, None]), -127, 127).astype(np.int8)
    return q.reshape(n, k), d16

def wq8_pack(wq, wsc, k):
    """Kernel W layout (g_q8_0_icodes): 34 B per 32-col group = [f16 scale, 32 i8 codes],
    groups interleaved down the row (row_bytes = (k//32)*34).
    NOTE: scale is written as RAW f16 BITS (wsc.view, not astype — a numeric cast
    would truncate the sub-1.0 scales to zero)."""
    n, g = wq.shape[0], k // 32
    out = np.zeros((n, g, 34), dtype=np.uint8)
    out[:, :, :2] = wsc.view(np.uint16).view(np.uint8).reshape(n, g, 2)
    out[:, :, 2:] = wq.astype(np.uint8).reshape(n, g, 32)
    return out.reshape(n, g * 34).astype(np.int8)

def gemm_ref(xq, xm, wq, wsc):
    """xq i8 [t,k], xm f32 [t,g,2], wq i8 [n,k], wsc f16 [n,g] -> y [t,n] f32."""
    t, k = xq.shape
    n = wq.shape[0]
    g = k // 32
    xqf = xq.astype(np.int64).reshape(t, g, 32)
    wqf = wq.astype(np.int64).reshape(n, g, 32)
    y = np.zeros((t, n), dtype=np.float64)
    for tok in range(t):
        intd = np.einsum('gk,ngk->gn', xqf[tok], wqf).astype(np.float64)
        y[tok] = (intd * xm[tok, :, 0].astype(np.float64)[:, None]
                  * wsc.astype(np.float64).T).sum(0)
    return y.astype(np.float32)

def save(name, arr):
    np.save(f"{OUT}/{name}.npy", arr)
    print(f"  {name:30s} {str(np.shape(arr)):24s} {arr.nbytes / 1e6:9.2f} MB", flush=True)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# ============================================================ [1] span refs
print("[1/8] rel_bias + span refs (full + swa)", flush=True)
rb = (0.1 * rng.standard_normal((1024, 16))).astype(np.float32)
save("rel_bias", rb)

def span_ref(q, r, rb, kget, vget, ctx, swa, length=16, start=None, first=0):
    """Exact (m, l, a) per (tok, hd, sp) as stored by the span kernel.

    Split count C = SPLITS (64 in the shipped program): pm/pl/po are
    (16, 24, C) / (16, 24, C, 32, 4) and s_eff is capped at C.

    start/first (P3): the span packet's start position and first token row.
    Defaults (start = ctx - length, first = 0) reproduce every pre-P3 case.
    Slot i of group cb covers token row first + cb + i (the kernel reads q/r
    row first+tok and writes output row first+tok); for the pre-P3 cases
    first=0 so row == tok exactly as before.

    Shared structure (both variants): one workgroup per span; scf.for cb = 0,4,8,12
    (4-token groups). Per cb group the kernel holds 4 SLOTS: slot i exists only
    when cb+i < length (has_i guard). A missing slot DUPLICATES slot 0's
    (tok_0, pos_0) — it counts into pos_last = max over the 4 slot positions, but
    is NEVER stored (its output keeps the buffer's fill value, 0). For length=16
    all 16 slots are real and pos_last = start+length-1; for length=1 all 4 slots
    are (tok_0, pos_0), so pos_last = pos_0 = start and the kernel reads keys
    [0, start] only — it does NOT peek to start+3.
    Per group: s_eff = min((pos0+1+7)//8, 64), chunk = (n_keys+s_eff-1)//s_eff,
    st = min(sp*chunk, n_keys), en = min(st+chunk, n_keys).
    sp < s_eff  -> (m,l,a) stored for each REAL slot (empty slot -> (-inf,0,0)).
    sp >= s_eff -> (-inf, 0, 0) stored explicitly for each REAL slot (the
    scf.if %sp_active else-branch of BOTH kernel variants); missing slots are
    never stored. (Earlier draft of this docstring claimed 'no store' here -
    false, but unobservable pre-P3: every earlier case has s_eff == 64.)

    SWA variant:  n_keys = pos_last - wlo0 + 1, wlo0 = max(0, pos0-1023); keys are
                  walked per-key over [wlo0+st, wlo0+en); per-token mask kp>=wlo_i
                  AND kp<=pos_i, wlo_i = max(0, pos_i-1023).
    Full variant: n_keys = pos_last + 1; ALL keys of [0, pos_i] attend (full
                  attention). The kernel walks [st, en) per 16-position page; pages
                  outside the 1024 bias window take a branchless fast path (no
                  per-key mask, no bias) because kp<=pos_i and dist>=1024 hold for
                  every key in them. Per-token mask kp<=pos_i only.
    Score = (q*k)/sqrt(128) + bias, bias = r . rel_bias[dist] if dist < 1024 else 0.

    Arena layout fact (g_kv_offset): K plane = rows [0, pool), V plane = rows
    [pool, 2*pool) with pool = ctx — the kernel's plane stride is pool, so the
    arena must be EXACTLY (2, ctx, 1024). Padding rows would silently shift the
    V plane under the kernel.
    """
    pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
    pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
    po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
    NEG = -3.40282347e38
    q64 = q.astype(np.float64) * SCALE
    r64 = r.astype(np.float64)
    rb64 = rb.astype(np.float64)
    if start is None:
        start = ctx - length
    for cb in range(0, length, 4):
        pos0 = start + cb
        # Kernel slot model: slot i real iff cb+i < length; missing slots
        # duplicate (tok_0, pos_0) and are never stored.
        slots = []
        for i in range(4):
            if cb + i < length:
                slots.append((cb + i, start + cb + i, True))
            else:
                slots.append((cb, pos0, False))
        pos_last = max(p for _, p, _ in slots)
        if swa:
            wlo0 = max(0, pos0 - 1023)
            n_keys = pos_last - wlo0 + 1
            s_eff = min((pos0 - wlo0 + 1 + 7) // 8, SPLITS)
        else:
            n_keys = pos_last + 1
            s_eff = min((pos0 + 1 + 7) // 8, SPLITS)
        chunk = (n_keys + s_eff - 1) // s_eff
        for sp in range(s_eff):
            st = min(sp * chunk, n_keys)
            en = min(st + chunk, n_keys)
            if en <= st:
                # Kernel stores (-inf, 0, 0) for each real slot in an empty span.
                for tok, _, stored in slots:
                    if stored:
                        row = first + tok
                        pm[row, :, sp] = NEG
                        pl[row, :, sp] = 0.0
                        po[row, :, sp, :, :] = 0.0
                continue
            if swa:
                keys = list(range(wlo0 + st, wlo0 + en))
            else:
                keys = list(range(st, en))  # full attention: all past keys attend
            ka = np.array(keys)
            K = np.stack([kget(kp) for kp in keys])
            V = np.stack([vget(kp) for kp in keys])
            for tok, pos_i, stored in slots:
                if not stored:
                    continue
                row = first + tok
                if swa:
                    wlo_i = max(0, pos_i - 1023)
                    sel = (ka >= wlo_i) & (ka <= pos_i)
                else:
                    sel = ka <= pos_i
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
        for sp in range(s_eff, SPLITS):
            for tok, _, stored in slots:
                if stored:
                    row = first + tok
                    pm[row, :, sp] = NEG
                    pl[row, :, sp] = 0.0
                    po[row, :, sp, :, :] = 0.0
    return pm, pl, po


def gen_s4deep_families(ctx, arena, K, V, q, r, rb, blocks, s4p_orig):
    """Write the all-deep 4-span family fixtures for one depth (see the
    P3_S4DEEP_STARTS doc block). s4p_orig is the s4p (per-row paged) origins
    array: s4deepp reuses the s4p arena/maps verbatim, and s4deepx places its
    per-row K_s/V_s under the SAME per-row permutations, so s4p_origins
    applies unchanged to both.

    Side-seeded only: never draws from the main rng stream, so every
    pre-existing fixture file stays byte-identical when this is added.
    """
    pool4 = 4 * blocks * 16

    def s4_meta(starts, row_of):
        m = np.zeros(40, dtype=np.int32)
        m[0] = 4
        for s, p in enumerate(starts):
            b = 4 + 9 * s
            m[b + 0] = 1          # length
            m[b + 1] = p          # start
            m[b + 3] = row_of(s)  # origins record (0 = identity map)
            m[b + 4] = s          # first (token row written)
        return m

    def s4_refs(starts, q_u, r_u, Ks, Vs):
        pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
        pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
        po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
        for s, p in enumerate(starts):
            ks_, vs_ = Ks[s], Vs[s]
            pmS, plS, poS = span_ref(q_u, r_u, rb,
                                     lambda kp: ks_[kp], lambda kp: vs_[kp],
                                     ctx, False, length=1, start=p, first=s)
            pm[s] = pmS[s]; pl[s] = plS[s]; po[s] = poS[s]
        return pm, pl, po

    # s4deep / s4deepd: identity map, base arena, base q/r.
    for tag, starts in (("s4deep", P3_S4DEEP_STARTS(ctx)),
                        ("s4deepd", P3_S4DEEPD_STARTS(ctx))):
        print(f"  ctx={ctx} p3 {tag} ref ...", flush=True)
        save(f"p3_{ctx}_{tag}_meta", s4_meta(starts, lambda s: 0))
        pm, pl, po = s4_refs(starts, q, r, [K] * 4, [V] * 4)
        save(f"p3_{ctx}_{tag}_pm", pm)
        save(f"p3_{ctx}_{tag}_pl", pl)
        save(f"p3_{ctx}_{tag}_po", po)

    # s4deepp: s4deep over the per-row paged pool (arena = p3_{ctx}_s4p_arena,
    # origins = p3_{ctx}_s4p_origins). Values are shared across rows (the
    # permutation moves data, not values) -> oracle is the base K/V per key.
    print(f"  ctx={ctx} p3 s4deepp ref ...", flush=True)
    save(f"p3_{ctx}_s4deepp_meta", s4_meta(P3_S4DEEP_STARTS(ctx), lambda s: s))
    pm, pl, po = s4_refs(P3_S4DEEP_STARTS(ctx), q, r, [K] * 4, [V] * 4)
    save(f"p3_{ctx}_s4deepp_pm", pm)
    save(f"p3_{ctx}_s4deepp_pl", pl)
    save(f"p3_{ctx}_s4deepp_po", po)

    # s4deepx: per-row independent K/V + per-row q/r rows (row isolation).
    a4x = np.zeros((2, pool4, 1024), dtype=arena.dtype)
    Ks, Vs = [], []
    kstream = np.random.default_rng(S4X_KV_SEED + ctx)
    for s in range(4):
        kraw = kstream.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
        vraw = kstream.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
        ek, ev = e4m3fn_encode(kraw), e4m3fn_encode(vraw)
        Ks.append(e4m3fn_decode(ek).astype(np.float64))
        Vs.append(e4m3fn_decode(ev).astype(np.float64))
        # Same per-row permutations as the s4p arena -> s4p_origins applies
        # unchanged (row s's map points into sub-pool [s*blocks, (s+1)*blocks)).
        pis = s4p_orig[40 + s * blocks:40 + (s + 1) * blocks] - s * blocks
        rows = ((s * blocks) + pis[np.arange(ctx) // 16]).astype(np.intp) \
               * 16 + np.arange(ctx) % 16
        a4x[0, rows] = ek
        a4x[1, rows] = ev
    save(f"p3_{ctx}_s4deepx_arena", a4x)
    # Per-row q/r rows 0..3 (rows 4..15 are never read: first=s, length 1
    # -> the kernel reads only q/r row s per span). Base scales match the
    # base span q/r (6.0 / 0.3).
    q4 = np.zeros((16, 3072), dtype=np.float32)
    r4 = np.zeros((16, 384), dtype=np.float32)
    for s in range(4):
        qr = np.random.default_rng(S4X_QR_SEED + ctx * 4 + s)
        q4[s] = (6.0 * qr.standard_normal(3072)).astype(np.float32)
        r4[s] = (0.3 * qr.standard_normal(384)).astype(np.float32)
    save(f"p3_{ctx}_s4deepx_q", q4)
    save(f"p3_{ctx}_s4deepx_r", r4)
    print(f"  ctx={ctx} p3 s4deepx ref ...", flush=True)
    save(f"p3_{ctx}_s4deepx_meta", s4_meta(P3_S4DEEP_STARTS(ctx), lambda s: s))
    pm, pl, po = s4_refs(P3_S4DEEP_STARTS(ctx), q4, r4, Ks, Vs)
    save(f"p3_{ctx}_s4deepx_pm", pm)
    save(f"p3_{ctx}_s4deepx_pl", pl)
    save(f"p3_{ctx}_s4deepx_po", po)

    # Placement invariant (both planes, 3000 sampled keys per row): where
    # row s's map resolves key kp, the stored code must decode to exactly
    # K_s[kp] / V_s[kp] - the oracle's values.
    crng = np.random.default_rng(S4X_CHK_SEED + ctx)
    for s in range(4):
        pis = s4p_orig[40 + s * blocks:40 + (s + 1) * blocks] - s * blocks
        ks = crng.choice(ctx, 3000, replace=False)
        prow = (s * blocks + pis[ks // 16]) * 16 + ks % 16
        for plane, KL in ((0, Ks), (1, Vs)):
            got = e4m3fn_decode(a4x[plane, prow])
            want = KL[s][ks]
            bad = got != want
            if bad.any():
                raise AssertionError(f"s4deepx placement invariant failed "
                                     f"row={s} plane={plane} key={int(ks[int(np.argmax(bad))])}")
    # Negative control: rows 0 and 1 page maps swapped vs their oracles.
    swap_orig = s4p_orig.copy()
    a0 = swap_orig[40:40 + blocks].copy()
    swap_orig[40:40 + blocks] = swap_orig[40 + blocks:40 + 2 * blocks]
    swap_orig[40 + blocks:40 + 2 * blocks] = a0
    save(f"p3_{ctx}_s4deepx_swap_origins", swap_orig)
    del Ks, Vs, a4x, q4, r4


sspan_cache = {}
for ctx in DEPTHS:
    if REUSE and KV == "f16":
        try:
            arena = np.load(f"{REUSE}/kv{ctx}_arena.npy").reshape(2, ctx, 1024)
            save(f"kv{ctx}_arena", arena)   # check file reads from OUT
            print(f"  reusing C2 arena kv{ctx}", flush=True)
        except FileNotFoundError:
            arena = (rng.uniform(-1, 1, (2, ctx, 1024))).astype(np.float16)
            save(f"kv{ctx}_arena", arena)
        K = arena[0].astype(np.float64)
    else:
        # EXACT (2, ctx, 1024): g_kv_offset(8) strides planes by pool=ctx, so the
        # V plane sits at row ctx. Padding rows would shift it under the kernel.
        if KV == "fp8":
            # e4m3fn codes, 1 byte per value: 1024 B/position/plane (the fp8
            # kernel's view<8x32x4xf8E4M3> at ko + j*1024, V at +pool*1024).
            # Quantizing the fixture is part of the kernel MODEL: the reference
            # decodes the stored codes exactly, so the case is an exactness gate.
            kraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
            vraw = rng.uniform(-1, 1, (ctx, 1024)).astype(np.float16)
            arena = np.stack([e4m3fn_encode(kraw), e4m3fn_encode(vraw)])
            save(f"kv{ctx}_arena", arena)
            K = e4m3fn_decode(arena[0]).astype(np.float64)
            V = e4m3fn_decode(arena[1]).astype(np.float64)
        else:
            arena = (rng.uniform(-1, 1, (2, ctx, 1024))).astype(np.float16)
            save(f"kv{ctx}_arena", arena)
            K = arena[0].astype(np.float64)
    if KV == "f16":
        V = arena[1].astype(np.float64)
    blocks = (ctx + 15) // 16          # 16-position pages; ctx % 16 == 0 -> exact
    # P2: non-identity page map + nonzero layer slot (8192 only, fixture size).
    # Both reuse the BASE span's (m,l,a) references: the data is unchanged, only
    # its placement in the arena (and the plane pair) moves.
    if ctx == 8192:
        # Side rng (seeded, NOT the main stream): keeps every pre-existing
        # fixture byte-identical when this block is regenerated.
        pi = np.random.default_rng(SEED + 990001 + ctx).permutation(blocks)
        p_orig = np.zeros(10 + blocks, dtype=np.int32)
        p_orig[8] = 40
        p_orig[10:] = pi.astype(np.int32)
        save(f"sspan_{ctx}_paged_origins", p_orig)
        rows = pi[np.arange(ctx) // 16].astype(np.intp) * 16 + np.arange(ctx) % 16
        p_arena = np.zeros_like(arena)
        p_arena[:, rows] = arena
        save(f"sspan_{ctx}_paged_arena", p_arena)
        l5 = np.zeros((12, ctx, 1024), dtype=arena.dtype)
        l5[10] = arena[0]          # layer 5 -> k plane 2*5, v plane 2*5+1
        l5[11] = arena[1]
        save(f"sspan_{ctx}_layer5_arena", l5)
    orig = np.zeros(10 + blocks, dtype=np.int32)
    orig[8] = 40                       # map_origin = 40 (record = 40 B)
    orig[10:] = np.arange(blocks, dtype=np.int32)
    save(f"sspan_{ctx}_origins", orig)
    meta = np.zeros(14, dtype=np.int32)
    meta[0] = 1                        # header[0] = count (active spans)
    meta[4] = 16                       # packets[0][0] = length
    meta[5] = ctx - 16                 # packets[0][1] = start
    meta[7] = 0                        # packets[0][3] = row
    meta[8] = 0                        # packets[0][4] = first
    save(f"sspan_{ctx}_meta", meta)

    q = (6.0 * rng.standard_normal((16, 3072))).astype(np.float32)
    r = (0.3 * rng.standard_normal((16, 384))).astype(np.float32)
    save(f"sspan_{ctx}_q", q)
    save(f"sspan_{ctx}_r", r)
    save(f"swa_{ctx}_q", q)
    save(f"swa_{ctx}_r", r)

    print(f"  ctx={ctx} full span ref ...", flush=True)
    pm, pl, po = span_ref(q, r, rb, lambda kp: K[kp], lambda kp: V[kp], ctx, False)
    save(f"sspan_{ctx}_pm", pm); save(f"sspan_{ctx}_pl", pl); save(f"sspan_{ctx}_po", po)

    # Production-shaped spans: draft_depth=0 verifies ~1 token per span, so the
    # span lengths that matter are 1..8 (16 stays the base case). Same
    # arena/q/r/origins as the base span; only the span packet and the
    # reference change.
    if ctx in (8192, 184000, 196608):
        for L in (1, 2, 4, 8):
            metaL = meta.copy(); metaL[4] = L; metaL[5] = ctx - L
            save(f"sspan_{ctx}_l{L}_meta", metaL)
            save(f"sspan_{ctx}_l{L}_origins", orig)   # origins shared with the base span
            print(f"  ctx={ctx} length={L} span ref ...", flush=True)
            pmL, plL, poL = span_ref(q, r, rb, lambda kp: K[kp], lambda kp: V[kp], ctx, False, length=L)
            save(f"sspan_{ctx}_l{L}_pm", pmL); save(f"sspan_{ctx}_l{L}_pl", plL); save(f"sspan_{ctx}_l{L}_po", poL)

    # P3: L1-qualification matrix fixtures. All length-1 cases reuse the base
    # span's q/r/origins; identity-map cases reuse the base kv arena too.
    # New data: per-case metas/references, the layer-5 arenas (12 planes),
    # per-depth paged arenas, and the 4-span per-row-paged fixture.
    # gen_checks25.py carries the same P3 matrix definition; keep in sync.
    if P3:
        # Shallow set covers the first page's internal/crossing boundaries
        # (s_eff 1..3; 16/17-slot 4-token groups); P3_BOUNDARY adds the
        # depth's tail page boundary(ies).
        p3_pos = sorted(set([0, 1, 7, 8, 15, 16, 17] + P3_BOUNDARY.get(ctx, [ctx - 1])))
        for p in p3_pos:
            metaP = np.zeros(14, dtype=np.int32)
            metaP[0] = 1
            metaP[4] = 1                 # length
            metaP[5] = p                 # start
            metaP[7] = 0                 # row
            metaP[8] = 0                 # first
            save(f"p3_{ctx}_pos{p}_meta", metaP)
            print(f"  ctx={ctx} p3 pos={p} ref ...", flush=True)
            pmP, plP, poP = span_ref(q, r, rb, lambda kp: K[kp], lambda kp: V[kp],
                                     ctx, False, length=1, start=p)
            save(f"p3_{ctx}_pos{p}_pm", pmP)
            save(f"p3_{ctx}_pos{p}_pl", plP)
            save(f"p3_{ctx}_pos{p}_po", poP)
        # Layer-5 arena: 12 planes, data at planes (10, 11) = (2*5, 2*5+1).
        # The kernel strides planes by pool*1024 B from the given buffer, so a
        # layer-5 launch of the SAME values reads planes 10/11 here. Layer 0
        # is the base kv arena itself (planes 0/1).
        l5a = np.zeros((12, ctx, 1024), dtype=arena.dtype)
        l5a[10] = arena[0]
        l5a[11] = arena[1]
        save(f"p3_{ctx}_layer5_arena", l5a)
        if ctx in (8192, 184000, 196608, 196607):
            # Non-identity page map: one origins record (row 0) + one map.
            # Side rng (SEED + 990001 + ctx): independent of every existing
            # fixture's draw, reproducible per depth.
            pi = np.random.default_rng(SEED + 990001 + ctx).permutation(blocks)
            p_orig = np.zeros(10 + blocks, dtype=np.int32)
            p_orig[8] = 40                    # map_origin = 40 B (record size)
            p_orig[10:] = pi.astype(np.int32)
            save(f"p3_{ctx}_paged_origins", p_orig)
            # Paged pool: blocks*16 rows (NOT ctx). The map may send the last
            # (possibly partial) logical page to the last pool row, where the
            # kernel can index row m*16+15 = blocks*16-1 > ctx-1 for odd ctx.
            # Even depths: blocks*16 == ctx, unchanged.
            p_pool = blocks * 16
            rows = pi[np.arange(ctx) // 16].astype(np.intp) * 16 + np.arange(ctx) % 16
            p_arena = np.zeros((2, p_pool, 1024), dtype=arena.dtype)
            p_arena[:, rows] = arena
            save(f"p3_{ctx}_paged_arena", p_arena)
            l5p = np.zeros((12, p_pool, 1024), dtype=arena.dtype)
            l5p[10] = p_arena[0]
            l5p[11] = p_arena[1]
            save(f"p3_{ctx}_pagedl5_arena", l5p)
            # Length-1 metas for the paged map (row 0 -> record 0 -> map).
            # Paged placement moves data, not values -> the references are the
            # identity pos0 / pos{ctx-1} references (gen_checks25 wires that).
            for tag, p in (("pg_l1", 0), ("pg_end", ctx - 1)):
                metaP = np.zeros(14, dtype=np.int32)
                metaP[0] = 1
                metaP[4] = 1
                metaP[5] = p
                metaP[7] = 0
                metaP[8] = 0
                save(f"p3_{ctx}_{tag}_meta", metaP)
            # 4 spans in ONE launch (identity map), starts spread across
            # first/penultimate page and last position (depth-relative).
            # s = span id = token row.
            s4_starts = P3_S4_STARTS(ctx)
            s4_meta = np.zeros(40, dtype=np.int32)
            s4_meta[0] = 4
            s4_pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
            s4_pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
            s4_po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
            for s, p in enumerate(s4_starts):
                b = 4 + 9 * s
                s4_meta[b + 0] = 1        # length
                s4_meta[b + 1] = p        # start
                s4_meta[b + 3] = 0        # row (identity origins record 0)
                s4_meta[b + 4] = s        # first
                print(f"  ctx={ctx} p3 s4 span={s} start={p} ref ...", flush=True)
                pmS, plS, poS = span_ref(q, r, rb, lambda kp: K[kp], lambda kp: V[kp],
                                         ctx, False, length=1, start=p, first=s)
                s4_pm[s] = pmS[s]
                s4_pl[s] = plS[s]
                s4_po[s] = poS[s]
            save(f"p3_{ctx}_s4_meta", s4_meta)
            save(f"p3_{ctx}_s4_pm", s4_pm)
            save(f"p3_{ctx}_s4_pl", s4_pl)
            save(f"p3_{ctx}_s4_po", s4_po)
            # 4-span PER-ROW paged: the production shape. Four concurrent
            # sessions = four workgroups in one launch, each with its OWN page
            # map: one shared pool of 4*blocks pages, row s owns sub-pool
            # [s*blocks, (s+1)*blocks) with its own random permutation and its
            # own origins record (record stride 40 B, map_origin in bytes).
            pool4 = 4 * blocks * 16
            r4 = np.random.default_rng(SEED + 770000 + ctx)
            pis = [r4.permutation(blocks) for _ in range(4)]
            s4p_orig = np.zeros(40 + 4 * blocks, dtype=np.int32)
            for s in range(4):
                s4p_orig[10 * s + 8] = 160 + 4 * s * blocks    # map_origin bytes
                # The physical map value IS the page index in the shared pool
                # (g_kv_offset8: unbounded, %blocks only sizes the map view)
                # -> row s's map must sit in sub-pool [s*blocks, (s+1)*blocks).
                s4p_orig[40 + s * blocks:40 + (s + 1) * blocks] = pis[s] + s * blocks
            save(f"p3_{ctx}_s4p_origins", s4p_orig)
            # Production placement invariant (Design A): key kp's data is K[kp],
            # stored in row s's sub-pool at physical page pis[s][page(kp)], i.e.
            # arena[map[page(kp)]*16 + inpage(kp)] == K[kp] for every key. The
            # permutation moves data, not values -> the oracle is K[kp].
            a4 = np.zeros((2, pool4, 1024), dtype=arena.dtype)
            for s in range(4):
                rs = ((s * blocks) + pis[s][np.arange(ctx) // 16]).astype(np.intp) \
                     * 16 + np.arange(ctx) % 16
                a4[0, rs] = arena[0]
                a4[1, rs] = arena[1]
            save(f"p3_{ctx}_s4p_arena", a4)
            l54 = np.zeros((12, pool4, 1024), dtype=arena.dtype)
            l54[10] = a4[0]
            l54[11] = a4[1]
            save(f"p3_{ctx}_s4pl5_arena", l54)
            s4p_meta = np.zeros(40, dtype=np.int32)
            s4p_meta[0] = 4
            s4p_pm = np.zeros((16, 24, SPLITS), dtype=np.float32)
            s4p_pl = np.zeros((16, 24, SPLITS), dtype=np.float32)
            s4p_po = np.zeros((16, 24, SPLITS, 32, 4), dtype=np.float32)
            for s, p in enumerate(s4_starts):
                b = 4 + 9 * s
                s4p_meta[b + 0] = 1        # length
                s4p_meta[b + 1] = p        # start
                s4p_meta[b + 3] = s        # row -> origins record s (own map)
                s4p_meta[b + 4] = s        # first
                print(f"  ctx={ctx} p3 s4p span={s} start={p} ref ...", flush=True)
                # Per-row placement, identical values: key kp's data is K[kp]
                # (the permutation moves data, not values). The kernel must
                # follow row s's map (sub-pool [s*blocks, (s+1)*blocks)) to
                # find it; a wrong sub-pool or identity-map assumption reads a
                # different random page and fails the oracle.
                pmS, plS, poS = span_ref(
                    q, r, rb,
                    lambda kp: K[kp],
                    lambda kp: V[kp],
                    ctx, False, length=1, start=p, first=s)
                s4p_pm[s] = pmS[s]
                s4p_pl[s] = plS[s]
                s4p_po[s] = poS[s]
            save(f"p3_{ctx}_s4p_meta", s4p_meta)
            save(f"p3_{ctx}_s4p_pm", s4p_pm)
            save(f"p3_{ctx}_s4p_pl", s4p_pl)
            save(f"p3_{ctx}_s4p_po", s4p_po)
            # All-deep 4-span families (production shape; V7 review: the s4
            # cells above are mixed-depth). Side-seeded; existing files stay
            # byte-identical.
            if ctx in (8192, 184000, 196608):
                gen_s4deep_families(ctx, arena, K, V, q, r, rb, blocks, s4p_orig)

    # SWA ring
    kr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    vr = (rng.uniform(-1, 1, (1040, 1024))).astype(np.float16)
    ring = np.zeros((2, 1040, 1024), dtype=np.float16)
    for s in range(1040):
        kp = ctx - 1039 + s
        ring[0, kp % 1040] = kr[s]
        ring[1, kp % 1040] = vr[s]
    save(f"swa_{ctx}_arena", ring)
    # 40B origin record: [read64, write64, _, fork64, map_origin] all zero:
    # start != fork(0) -> reader = write64 + swa_off = 0 -> ring at arena offset 0.
    sorig = np.zeros(10, dtype=np.int32)
    save(f"swa_{ctx}_origins", sorig)
    save(f"swa_{ctx}_meta", meta)

    RK = ring[0].astype(np.float64)
    RV = ring[1].astype(np.float64)
    print(f"  ctx={ctx} swa span ref ...", flush=True)
    pm, pl, po = span_ref(q, r, rb,
                          lambda kp: RK[kp % 1040], lambda kp: RV[kp % 1040],
                          ctx, True)
    save(f"swa_{ctx}_pm", pm); save(f"swa_{ctx}_pl", pl); save(f"swa_{ctx}_po", po)
    print(f"  ctx={ctx} done", flush=True)

# ============================================================ [2] combine
print("[2/8] combine", flush=True)

def combine_case(name, ctx, sliding):
    pos = ctx - 16
    pm = rng.standard_normal((16, 24, SPLITS)).astype(np.float32)
    pl = np.exp(rng.standard_normal((16, 24, SPLITS))).astype(np.float32)
    po = rng.standard_normal((16, 24, SPLITS, 32, 4)).astype(np.float32)
    sinks = rng.uniform(-1, 1, (16, 24)).astype(np.float32)
    gate = rng.standard_normal((16, 24, 32, 4)).astype(np.float32)
    info = np.zeros((16, 4), dtype=np.int32)
    info[:, 0] = 0
    info[:, 1] = pos + np.arange(16)
    info[:, 2] = 1
    save(f"{name}_pm", pm); save(f"{name}_pl", pl); save(f"{name}_po", po)
    save(f"{name}_sinks", sinks); save(f"{name}_gate", gate)
    save(f"{name}_info", info)
    codes = np.zeros((16, 96, 8), dtype=np.int32)
    codes8 = np.zeros((16, 96, 32), dtype=np.int8)
    meta = np.zeros((16, 96, 2), dtype=np.float32)
    for tok in range(16):
        p = pos + tok
        w_low = max(0, p - 1023) if sliding else 0
        s_eff = min(((p - w_low + 1) + 7) // 8, SPLITS)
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
                # Kernel chain (exact f32): amax (exact max) -> d = amax/127 (f32 div)
                # -> sc = v/d (f32 div) -> roundf -> fptosi. Emulate in f32 so codes
                # match bit-exact except the kernel's own f32 res (1-ulp input diff).
                amax = np.abs(r32).max()
                if amax == 0:
                    continue
                d64 = np.float32(float(amax) / 127.0)
                sc = r32 / d64
                qq = np.rint(sc).astype(np.int8)
                sub = qq.reshape(8, 4)
                codes[tok, g] = pack_i8_i32(sub.reshape(1, 32))[0]
                codes8[tok, g] = qq
                meta[tok, g, 0] = np.float32(np.float16(np.float32(d64)))
                meta[tok, g, 1] = float(int(qq.sum()))
    save(f"{name}_codes", codes)
    # Per-code-byte reference (16x96x32 i8, natural order) for the structural
    # gate in gen_checks25 (close.signed on the unpacked codes) and the numeric
    # dequant comparison in verify_dequant.py (codes * d16).
    save(f"{name}_codes_i8", codes8)
    save(f"{name}_meta", meta)
    print(f"  {name} done", flush=True)

combine_case("cmb", 8192, 0)
combine_case("cmb_swa", 1104, 1)

# ============================================================ [3] q8 GEMMs
print("[3/8] q8 GEMMs", flush=True)
h = (0.5 * rng.standard_normal((16, 2304))).astype(np.float32)
save("h2304", h)
h16 = (0.5 * rng.standard_normal((16, 3072))).astype(np.float32)
save("h3072", h16)
ctrlx = (0.5 * rng.standard_normal((16, 4608))).astype(np.float32)
save("ctrlx4608", ctrlx)

hxq, hxm = quant_q8(h)
hxq_i32 = pack_i8_i32(hxq).reshape(16, 72, 8)
_hx_flat = np.zeros(16 * 2880, dtype=np.int8)
_hx_flat[:36864] = hxq.reshape(-1)
_hx_flat[36864:] = hxm.reshape(-1).view(np.int8)
save("mvq_x_flat", _hx_flat)
save("mvq_xq", hxq_i32)
save("mvq_xm", hxm)
for n in (384, 1024, 3072):
    wq, wsc = wq8_gen(n, 2304, 1000 + n)
    save(f"mvq_{n}_w", wq8_pack(wq, wsc, 2304))
    save(f"mvq_{n}_y", gemm_ref(hxq, hxm, wq, wsc))

for n, tag in ((1024, "kv"), (3072, "qg")):
    wq1, wsc1 = wq8_gen(n, 2304, 2000 + n)
    wq2, wsc2 = wq8_gen(n, 2304, 3000 + n)
    save(f"mvqp_{tag}_{n}_w1", wq8_pack(wq1, wsc1, 2304))
    save(f"mvqp_{tag}_{n}_w2", wq8_pack(wq2, wsc2, 2304))
    save(f"mvqp_{tag}_{n}_y1", gemm_ref(hxq, hxm, wq1, wsc1))
    save(f"mvqp_{tag}_{n}_y2", gemm_ref(hxq, hxm, wq2, wsc2))

wq, wsc = wq8_gen(2304, 3072, 4000)
save("mvqk3072_w", wq8_pack(wq, wsc, 3072))
h16q, h16xm = quant_q8(h16)
_h16_flat = np.zeros(16 * 3840, dtype=np.int8)
_h16_flat[:49152] = h16q.reshape(-1)
_h16_flat[49152:] = h16xm.reshape(-1).view(np.int8)
save("mvqk3072_x_flat", _h16_flat)
save("mvqk3072_xq", pack_i8_i32(h16q).reshape(16, 96, 8))
save("mvqk3072_xm", h16xm)
save("mvqk3072_y", gemm_ref(h16q, h16xm, wq, wsc))

# ============================================================ [4] f32 GEMMs
print("[4/8] f32 GEMMs", flush=True)
wr = np.random.default_rng(SEED + 5000)
w_router = (0.5 * wr.standard_normal((128, 2304))).astype(np.float32)
save("mvf32_router_w", w_router)
save("mvf32_router_y", (h.astype(np.float64) @ w_router.astype(np.float64).T).astype(np.float32))
wr2 = np.random.default_rng(SEED + 6000)
w_ctrl = (0.5 * wr2.standard_normal((64, 4608))).astype(np.float32)
save("mvf32_ctrl_w", w_ctrl)
save("mvf32_ctrl_y", (ctrlx.astype(np.float64) @ w_ctrl.astype(np.float64).T).astype(np.float32))

# ============================================================ [5] MoE nvfp4
print("[5/8] MoE nvfp4 weights + refs", flush=True)
GU_ROW = 1296
DN_ROW = 648
gu_w = np.zeros(128 * 2304 * GU_ROW, dtype=np.uint8)
dn_w = np.zeros(128 * 2304 * DN_ROW, dtype=np.uint8)

h_moe = h.copy()
mxq, mxm = quant_q8(h_moe)
# gu kernel: xrows = tokens/8; production t=16 decode launches gu[1152, ta=128]
# (ta = t*8, %ta = index.mul %t, %cKU) -> xrows = 16. Keep the 2-row buffer for
# the t=16 check case, add the 16-row buffer for the t=128 (production) case.
_gx_rows = 16
_gx_flat16 = np.zeros(_gx_rows * 2880, dtype=np.int8)
_gx_flat16[:_gx_rows * 2304] = mxq[:_gx_rows].reshape(-1)
_gx_flat16[_gx_rows * 2304:] = mxm[:_gx_rows].reshape(-1).view(np.int8)
_gx_flat2 = _gx_flat16[:2 * 2880].copy()
save("moe_gu_x_flat", _gx_flat2)
save("moe_gu_x_flat128", _gx_flat16)
act = (0.5 * rng.standard_normal((128, 1152))).astype(np.float32)
axq, axm = quant_q8(act)
_ax_flat = np.zeros(128 * 1440, dtype=np.int8)
_ax_flat[:147456] = axq.reshape(-1)
_ax_flat[147456:] = axm.reshape(-1).view(np.int8)
save("moe_act_x_flat", _ax_flat)
save("moe_act_xq_i32", pack_i8_i32(axq).reshape(128, 36, 8))
save("moe_act_xm", axm)
gus = (0.1 + 0.02 * rng.uniform(0, 1, 128)).astype(np.float32)
save("moe_gus", gus)
ids_distinct = np.arange(128, dtype=np.int32)
save("moe_ids", ids_distinct)
save("moe_ids0", np.zeros(128, dtype=np.int32))

gu_y = np.zeros((16, 1152), dtype=np.float32)     # token t -> expert t (ids=arange)
gu_y1 = np.zeros((16, 1152), dtype=np.float32)   # token t -> expert 0 (ids=zeros)
gu_y128 = np.zeros((128, 1152), dtype=np.float32)  # production: slots 0..127, ids=arange
gu_y1128 = np.zeros((128, 1152), dtype=np.float32) # production: ids=zeros
dn_y = np.zeros((128, 2304), dtype=np.float32)
dn_y1 = np.zeros((128, 2304), dtype=np.float32)

mxq64 = mxq.astype(np.int64)
axq64 = axq.astype(np.int64)

def gu_row_refs(e, rows_xq, rows_xm, out):
    """out [n_xrows, 1152]: act = f(dot(xrow, gate_e), dot(xrow, up_e))."""
    seg = gu_w[(e * 2304 * GU_ROW):((e + 1) * 2304 * GU_ROW)].copy()
    gate = seg[:1152 * GU_ROW].reshape(1152, 36, 36)
    up = seg[1152 * GU_ROW:].reshape(1152, 36, 36)
    gc, gs = nvfp4_dequant_rows(gate.reshape(1152, 36 * 36))
    uc, us = nvfp4_dequant_rows(up.reshape(1152, 36 * 36))
    gscales = E4M3[gs]     # [1152, 144]
    uscales = E4M3[us]
    gcb = CB[gc]           # [1152, 144, 16] codebook values
    ucb = CB[uc]
    for xr in range(rows_xq.shape[0]):
        xg = mxq64[xr].reshape(144, 16)
        gd = (gcb * xg[None, :, :]).sum(2)     # [1152, 144] intdot over 16 codes
        ud = (ucb * xg[None, :, :]).sum(2)
        gdot = (gd * mxm[xr, np.arange(144) // 2, 0].astype(np.float64)
                * gscales).sum(1)
        udot = (ud * mxm[xr, np.arange(144) // 2, 0].astype(np.float64)
                * uscales).sum(1)
        gsum = gdot * float(gus[e])
        usum = udot * float(gus[e])
        out[xr] = ((4.0 * np.tanh(gsum / 4.0) * sigmoid(gsum))
                   * (25.0 * np.tanh(usum / 25.0))).astype(np.float32)

def dn_row_refs(e, rows_xq, rows_xm, out):
    seg = dn_w[(e * 2304 * DN_ROW):((e + 1) * 2304 * DN_ROW)].copy()
    rows = seg.reshape(2304, 18, 36)
    c, s = nvfp4_dequant_rows(rows.reshape(2304, 18 * 36))
    sv = E4M3[s]              # [2304, 72]
    wcb = CB[c]               # [2304, 72, 16]
    for a in range(rows_xq.shape[0]):
        xg = axq64[a].reshape(72, 16)
        d = (wcb * xg[None, :, :]).sum(2)     # [2304, 72] intdot over 16 codes
        y = (d * rows_xm[a, np.arange(72) // 2, 0].astype(np.float64) * sv).sum(1)
        out[a] = y.astype(np.float32)

for e in range(128):
    wmr = np.random.default_rng(SEED + 7000 + e)
    vgate = (0.5 * wmr.standard_normal((1152, 2304))).astype(np.float64)
    vup = (0.5 * wmr.standard_normal((1152, 2304))).astype(np.float64)
    gu_w[(e * 2304 * GU_ROW):(e * 2304 + 1152) * GU_ROW] = \
        nvfp4_quant_rows(vgate).reshape(-1)
    gu_w[((e * 2304 + 1152) * GU_ROW):((e + 1) * 2304 * GU_ROW)] = \
        nvfp4_quant_rows(vup).reshape(-1)
    wmr2 = np.random.default_rng(SEED + 8000 + e)
    vdn = (0.5 * wmr2.standard_normal((2304, 1152))).astype(np.float64)
    dn_w[(e * 2304 * DN_ROW):((e + 1) * 2304 * DN_ROW)] = \
        nvfp4_quant_rows(vdn).reshape(-1)
    # gu kernel: slot a reads x row a//8 and expert ids[a]; ids=arange -> slot a
    # -> expert a. Compute all 16 x rows for expert e in one call; scatter:
    #   t=16 case (xrows=2): gu_y[a] = row(a//8) for a<16
    #   t=128 (production): gu_y128[a] = row(a//8) for a<128
    tmp2 = np.empty((_gx_rows, 1152), dtype=np.float32)
    gu_row_refs(e, mxq64[0:_gx_rows], mxm[0:_gx_rows], tmp2)
    if e < 16:
        gu_y[e] = tmp2[e // 8]
    gu_y128[e] = tmp2[e // 8]
    if e == 0:
        gu_y1[:] = np.repeat(tmp2[:2], 8, axis=0)
        gu_y1128[:] = np.repeat(tmp2, 8, axis=0)
    if e == 0:
        dn_row_refs(0, axq64[:128], axm[:128], dn_y1)
    dn_row_refs(e, axq64[e:e + 1], axm[e:e + 1], dn_y[e:e + 1])
    if e % 16 == 0:
        print(f"  expert {e}/128", flush=True)
save("moe_gu_w", gu_w.astype(np.int8))
save("moe_dn_w", dn_w.astype(np.int8))
save("moe_gu_y", gu_y)
save("moe_gu_y1", gu_y1)
save("moe_gu_y128", gu_y128)
save("moe_gu_y1128", gu_y1128)
save("moe_dn_y", dn_y)
save("moe_dn_y1", dn_y1)

# ------------------------------------------------ topk / moe combine
# Designed logits: probs strictly separated by 0.0075 (>> 1e-6 hardware-sigmoid
# error), so the 8-round argmax order is deterministic; random bias kept small.
tlog = np.zeros((16, 128), dtype=np.float32)
for e in range(128):
    p = np.float32(0.005 + 0.0075 * e)
    tlog[:, e] = np.float32(float(np.log(p / (1.0 - p))))
np.random.seed(2501)
shuf = np.random.permutation(128)
tlog = np.ascontiguousarray(tlog[:, shuf])  # fancy-index result is F-order; IREE wants C
# slot s now holds the logit of original slot shuf[s], so sigmoid(tlog[s]) = 0.005+0.0075*shuf[s]
save("topk_logits", tlog)
tbias = (0.1 * np.random.standard_normal(128)).astype(np.float32)
np.random.seed(2502)
tds = (0.5 + 0.01 * np.random.uniform(0, 1, 128)).astype(np.float32)
np.random.seed(2500)
save("topk_bias", tbias)
save("topk_dn_scale", tds)
# Reference: kernel arithmetic in exact f32 (same op order).
prob_f = np.empty((16, 128), dtype=np.float32)
for e in range(128):
    p = np.float32(0.005 + 0.0075 * float(shuf[e]))
    prob_f[:, e] = p
b32 = tbias.astype(np.float32)
ids_ref = np.zeros((16, 8), dtype=np.int32)
wts_ref = np.zeros((16, 8), dtype=np.float32)
for tok in range(16):
    score = (prob_f[tok] + b32[tok]).astype(np.float32)
    total = np.float32(0.0)
    sel = []
    for kk in range(8):
        w = int(np.argmax(score.astype(np.float64)))
        ids_ref[tok, kk] = w
        pw = prob_f[tok, w]
        total = np.float32(float(total) + float(pw))   # f32 add, kernel order
        sel.append(pw)
        score[w] = np.float32(-3.40282347e38)
    # kernel: wsum = final total after all 8 rounds
    wsum = np.float32(float(total) + 1e-20)
    for kk in range(8):
        wn = np.float32(float(sel[kk]) / float(wsum))
        wns = np.float32(float(wn) * 8.0)
        wts_ref[tok, kk] = np.float32(float(wns) * float(tds[ids_ref[tok, kk]]))
save("topk_ids", ids_ref)
save("topk_wts", wts_ref)

ys = (0.5 * rng.standard_normal((16, 8, 2304))).astype(np.float32)
save("mcomb_ys", ys)
u = np.abs(rng.standard_normal((16, 8)))
mwt = (u / u.sum(axis=1, keepdims=True) * 8.0).astype(np.float32)
save("mcomb_wts", mwt)
save("mcomb_y", (mwt[:, :, None] * ys.astype(np.float64)).sum(1).astype(np.float32))

# ============================================================ [6] head GEMM
print("[6/8] head GEMM weights + ref", flush=True)
V = 200064
VOCAB = 200058
wv = np.zeros((V, 2448), dtype=np.uint8)
wmr = np.random.default_rng(SEED + 9000)
wvq = np.zeros((V, 2304), dtype=np.int8)
wvsc = np.zeros((V, 72), dtype=np.float16)
for row0 in range(0, V, 4096):
    hi = min(row0 + 4096, V)
    blk = (0.5 * wmr.standard_normal((hi - row0, 2304))).astype(np.float32)
    b = blk.reshape(hi - row0, 72, 32)
    amax = np.abs(b).max(2)
    d16 = (amax / np.float32(127.0)).astype(np.float16)
    d32 = np.where(d16 == 0, np.float32(1.0), d16.astype(np.float32))
    q = np.clip(np.rint(b / d32[:, :, None]), -127, 127).astype(np.int8)
    wvq[row0:hi] = q.reshape(hi - row0, 2304)
    wvsc[row0:hi] = d16
# head_w: same 34 B interleaved blocks as wq8_pack ([f16 scale bits, 32 i8 codes])
wvb = wv.reshape(V, 72, 34)
wvb[:, :, :2] = wvsc.view(np.uint16).view(np.uint8).reshape(V, 72, 2)
wvb[:, :, 2:] = wvq.astype(np.uint8).reshape(V, 72, 32)
save("head_w", wv.astype(np.int8))
hmeta = np.zeros(14, dtype=np.int32)
hmeta[0] = 1
hmeta[4] = 16            # packet[0] = length -> x row = input(0) + length - 1 = 15
hmeta[5] = 0             # packet[1] = start (unused by head)
hmeta[7] = 0             # packet[3] = row
hmeta[8] = 0             # packet[4] = input/first
hmeta[10] = 1            # packet[6] = flags; bit0 = selected (kernel skips span if 0)
save("head_meta", hmeta)

xg = hxq.astype(np.int64)[15].reshape(72, 32)
logits = np.full(V, -3.40282347e+38, dtype=np.float64)
for row0 in range(0, VOCAB, 4096):
    hi = min(row0 + 4096, VOCAB)
    wd = wvq[row0:hi].astype(np.int64).reshape(hi - row0, 72, 32)
    intd = np.einsum('gk,rgk->rg', xg, wd)
    logits[row0:hi] = (intd * hxm[15, :, 0].astype(np.float64)[None, :]
                       * wvsc[row0:hi].astype(np.float64)).sum(1)
save("head_logits", logits.astype(np.float32))

# ============================================================ [7] quant
print("[7/8] quant fixtures", flush=True)
save("q8a_x", h)
save("q8a_codes", pack_i8_i32(hxq).reshape(16, 72, 8))
save("q8a_meta", hxm)
save("q8b_x", act)
save("q8b_codes", pack_i8_i32(axq).reshape(128, 36, 8))
save("q8b_meta", axm)

# ============================================================ [8] summary
print("[8/8] summary", flush=True)
tot = 0
for f in sorted(os.listdir(OUT)):
    if f == "PROGRAM.sha256":
        continue
    tot += os.path.getsize(f"{OUT}/{f}")
print(f"total fixtures: {tot / 1e9:.2f} GB in {OUT}")

# ---- fixture provenance stamp (RESULTS.md §31 gate) ----
# Readers refuse a fixture dir without a stamp that matches the program under
# test. Precedent format: tools/c2/ablation/sconvt16/fix_sc16.sha256.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixture_program as fpx
if PROGRAM:
    v = fpx.write_stamp(OUT, program=PROGRAM)
    print(f"[stamp] {OUT}/PROGRAM.sha256 = {v[:16]}... ({os.path.basename(PROGRAM)})")
elif REUSE and os.path.exists(fpx.stamp_path(REUSE)):
    # Reusing an existing fixture dir: inherit its provenance (the program
    # THOSE fixtures were generated for); a conflicting OUT stamp refuses.
    src_v, src_n = fpx.read_stamp(REUSE)
    fpx._stamp_raw(OUT, src_v, src_n)
    print(f"[stamp] inherited PROGRAM.sha256 from {REUSE}: {src_v[:16]}... ({src_n})")
else:
    fpx.write_stamp(OUT)
    print(f"[stamp] {OUT}/PROGRAM.sha256 = UNKNOWN (no C25_PROGRAM/program arg; "
          f"readers will refuse this dir for any timing run)", flush=True)
print("DONE")
