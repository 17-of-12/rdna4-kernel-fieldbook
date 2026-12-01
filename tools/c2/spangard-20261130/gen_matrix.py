#!/usr/bin/env python3
"""SpanGuard matrix: deterministic inputs + per-run bridge workdirs.

Usage:
    python3 gen_matrix.py <outroot> --hsaco-dir <dir>

<dir> must contain span.hsaco and guard.hsaco; they are copied into
<outroot>/shared/ and symlinked into every workdir (the harness resolves
spec paths relative to the workdir).

Layout under <outroot>:
    shared/            q, r, rel_bias, arena (e4m3), origins   (one copy)
    cfg<A-F>/dec/      decision-kernel run (spec.json, metadata, guard.hsaco)
    cfg<A-F>/body/     routed body run (the NEW guard's routing decision)
    cfg<A-F>/l1/       counterfactual run: the OLD routing -> L1, configs
                       A and F only (the ones the t == spans proxy misroutes)
    Dneg/body/         negative control: config D, one q f32 perturbed by +0.5
    manifest.json      expectations + input hashes

The gate (oracle.py) compares the emulator outputs against an f64
reference of the two span kernels.

Config table (one row per span slot; t = total active tokens):

    cfg  spans count lengths     starts            rows    firsts  t
    A     2     1   [2,0]        [64,128]          [0,1]   [0,2]   2
    B     2     1   [1,0]        [48,96]           [0,1]   [0,1]   1
    C     4     4   [1,2,4,16]   [0,1,3,7]         [0..3]  [0,1,3,7] 23
    D     4     4   [1,1,1,1]    [256,512,1024,1536] [0..3] [0,1,2,3] 4
    E     2     2   [1,1]        [32,40]           [0,1]   [0,1]   2
    F     4     3   [2,1,1,0]    [64,128,192,256]  [0..3]  [0,2,3,4] 4

New guard (all lengths == 1):   A:0 B:0 C:0 D:1 E:1 F:0
Old proxy (t == spans):         A:1 B:0 C:0 D:1 E:1 F:1
Routed body (new guard):        A:general B:general C:general D:l1 E:l1 F:general
"""
import argparse
import hashlib
import json
import math
import os
import struct

MASK64 = (1 << 64) - 1

POOL = 1600          # positions per plane (layer 0); max start 1536 < POOL
BLOCKS = POOL // 16  # 16-position pages
T_MAX = 23           # max token count in the matrix (config C)
ROWS = 4             # session rows in the matrix
LAYER = 0
SEED = 0x5A5E1C0DE   # fixed campaign seed
INIT = 0x37          # pm/pl/po fill byte (f32 0x37373737 ~ 9.3e-6)

CONFIGS = {
    "A": dict(spans=2, count=1, lengths=[2, 0], starts=[64, 128],
              rows=[0, 1], firsts=[0, 2], t=2),
    "B": dict(spans=2, count=1, lengths=[1, 0], starts=[48, 96],
              rows=[0, 1], firsts=[0, 1], t=1),
    "C": dict(spans=4, count=4, lengths=[1, 2, 4, 16], starts=[0, 1, 3, 7],
              rows=[0, 1, 2, 3], firsts=[0, 1, 3, 7], t=23),
    "D": dict(spans=4, count=4, lengths=[1, 1, 1, 1],
              starts=[256, 512, 1024, 1536], rows=[0, 1, 2, 3],
              firsts=[0, 1, 2, 3], t=4),
    "E": dict(spans=2, count=2, lengths=[1, 1], starts=[32, 40],
              rows=[0, 1], firsts=[0, 1], t=2),
    "F": dict(spans=4, count=3, lengths=[2, 1, 1, 0],
              starts=[64, 128, 192, 256], rows=[0, 1, 2, 3],
              firsts=[0, 2, 3, 4], t=4),
}

# Routing expectations (new guard = all per-span lengths == 1).
EXPECTED = {
    "A": dict(new=0, old=1, body="g_ink_attn_split_span"),
    "B": dict(new=0, old=0, body="g_ink_attn_split_span"),
    "C": dict(new=0, old=0, body="g_ink_attn_split_span"),
    "D": dict(new=1, old=1, body="g_ink_attn_split_span_l1"),
    "E": dict(new=1, old=1, body="g_ink_attn_split_span_l1"),
    "F": dict(new=0, old=1, body="g_ink_attn_split_span"),
}


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31))


def f32_stream(seed, n):
    """n f32 values in (-1, 1), splitmix64-driven, deterministic."""
    state = seed & MASK64
    out = bytearray(n * 4)
    for i in range(n):
        state, z = splitmix64(state)
        v = ((z >> 40) & 0x7FFFFF) / 4194304.0 - 1.0
        struct.pack_into("<f", out, i * 4, v)
    return bytes(out)


def _rne(m):
    """Round m in [0, 8) to nearest even integer in 0..8."""
    fl = int(math.floor(m))
    frac = m - fl
    if frac > 0.5:
        return fl + 1
    if frac < 0.5:
        return fl
    return fl if fl % 2 == 0 else fl + 1


def e4m3_encode(x):
    """Round x (|x| <= 448) to e4m3fn, return the byte (int)."""
    if x != x:
        return 0x7F
    neg = x < 0.0
    ax = -x if neg else x
    if ax == 0.0:
        bits = 0
    elif ax < 2.0 ** -6:
        bits = _rne(ax / 2.0 ** -6 * 8.0)
    else:
        ee = math.floor(math.log2(ax))
        e = ee + 7
        m = _rne((ax / 2.0 ** ee - 1.0) * 8.0)
        if m == 8:
            m, e = 0, e + 1
        if e > 15:
            bits = 0x7E
        else:
            bits = (e << 3) | m
    return ((1 << 7) if neg else 0) | bits


def e4m3_stream(seed, n_bytes):
    """n_bytes of e4m3fn values quantized from U(-1, 1), splitmix64-driven."""
    state = seed & MASK64
    out = bytearray(n_bytes)
    for i in range(n_bytes):
        state, z = splitmix64(state)
        v = ((z >> 40) & 0x7FFFFF) / 4194304.0 - 1.0
        out[i] = e4m3_encode(v)
    return bytes(out)


def metadata_blob(count, spans, lengths, starts, rows, firsts):
    """16-byte header (i32[0] = count) + 9xi32 packets: length,start,_,row,first,_,_,_,_."""
    header = struct.pack("<4i", count, 0, 0, 0)
    pkts = b"".join(
        struct.pack("<9i", lengths[s], starts[s], 0, rows[s], firsts[s], 0, 0, 0, 0)
        for s in range(spans))
    return header + pkts


def origins_blob(rows_n, blocks_n):
    """5xi64 record per row (word 4 = map offset) + identity page map (i32 per block)."""
    map_off = rows_n * 40
    recs = b"".join(struct.pack("<5q", 0, 0, 0, 0, map_off) for _ in range(rows_n))
    return recs + struct.pack("<%di" % blocks_n, *range(blocks_n))


def dec_spec(cfg):
    return {
        "hsaco": "guard.hsaco",
        "kernel": "g_spanguard_decision",
        "grid": [1, 1, 1], "block": [32, 1, 1],
        "args": [
            {"type": "index", "value": cfg["t"]},
            {"type": "index", "value": cfg["spans"]},
            {"type": "buffer", "role": "input", "file": "metadata.raw"},
            {"type": "buffer", "role": "output", "file": "decision.raw",
             "size_bytes": 8, "init": 0xFF},
        ],
    }


def body_spec(cfg, kernel):
    return {
        "hsaco": "span.hsaco",
        "kernel": kernel,
        "grid": [cfg["spans"], 8, 256], "block": [96, 1, 1],
        "args": [
            {"type": "index", "value": cfg["t"]},
            {"type": "index", "value": cfg["spans"]},
            {"type": "index", "value": BLOCKS},
            {"type": "index", "value": POOL},
            {"type": "index", "value": LAYER},
            {"type": "buffer", "role": "input", "file": "metadata.raw"},
            {"type": "buffer", "role": "input", "file": "origins.raw"},
            {"type": "buffer", "role": "input", "file": "q.raw"},
            {"type": "buffer", "role": "input", "file": "r.raw"},
            {"type": "buffer", "role": "input", "file": "rel_bias.raw"},
            {"type": "buffer", "role": "input", "file": "arena.raw"},
            {"type": "buffer", "role": "output", "file": "pm.raw",
             "size_bytes": T_MAX * 24 * 256 * 4, "init": INIT},
            {"type": "buffer", "role": "output", "file": "pl.raw",
             "size_bytes": T_MAX * 24 * 256 * 4, "init": INIT},
            {"type": "buffer", "role": "output", "file": "po.raw",
             "size_bytes": T_MAX * 24 * 256 * 128 * 4, "init": INIT},
        ],
    }


def write_workdir(wdir, spec, meta, qblob=None, shared=None):
    """One bridge workdir: spec.json + metadata + input links/copies."""
    os.makedirs(wdir, exist_ok=True)
    with open(os.path.join(wdir, "spec.json"), "w") as f:
        json.dump(spec, f, indent=1)
    with open(os.path.join(wdir, "metadata.raw"), "wb") as f:
        f.write(meta)
    for name in ("origins.raw", "r.raw", "rel_bias.raw", "arena.raw",
                 "span.hsaco", "guard.hsaco"):
        p = os.path.join(wdir, name)
        if os.path.lexists(p):
            os.unlink(p)
        os.symlink(os.path.join(shared, name), p)
    qp = os.path.join(wdir, "q.raw")
    if os.path.lexists(qp):
        os.unlink(qp)
    if qblob is None:
        os.symlink(os.path.join(shared, "q.raw"), qp)
    else:
        with open(qp, "wb") as f:
            f.write(qblob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outroot")
    ap.add_argument("--hsaco-dir", required=True,
                    help="dir with span.hsaco and guard.hsaco")
    args = ap.parse_args()
    root = os.path.abspath(args.outroot)
    shared = os.path.join(root, "shared")
    os.makedirs(shared, exist_ok=True)

    for name in ("span.hsaco", "guard.hsaco"):
        src = os.path.join(args.hsaco_dir, name)
        with open(src, "rb") as f:
            blob = f.read()
        with open(os.path.join(shared, name), "wb") as f:
            f.write(blob)

    q = f32_stream(SEED ^ 0x11, T_MAX * 24 * 128)
    r = f32_stream(SEED ^ 0x22, T_MAX * 24 * 16)
    rb = f32_stream(SEED ^ 0x33, 1024 * 16)
    arena = e4m3_stream(SEED ^ 0x44, 2 * POOL * 1024)
    origins = origins_blob(ROWS, BLOCKS)

    shared_files = {"q.raw": q, "r.raw": r, "rel_bias.raw": rb,
                    "arena.raw": arena, "origins.raw": origins}
    manifest = {"shared": {}, "configs": {}}
    for name, blob in shared_files.items():
        with open(os.path.join(shared, name), "wb") as f:
            f.write(blob)
    for name in ("q.raw", "r.raw", "rel_bias.raw", "arena.raw",
                 "origins.raw", "span.hsaco", "guard.hsaco"):
        with open(os.path.join(shared, name), "rb") as f:
            manifest["shared"][name] = hashlib.sha256(f.read()).hexdigest()

    runs = []  # (label, workdir) in run order
    for name, cfg in sorted(CONFIGS.items()):
        cdir = os.path.join(root, "cfg" + name)
        meta = metadata_blob(cfg["count"], cfg["spans"], cfg["lengths"],
                             cfg["starts"], cfg["rows"], cfg["firsts"])
        exp = EXPECTED[name]

        w = os.path.join(cdir, "dec")
        write_workdir(w, dec_spec(cfg), meta, shared=shared)
        runs.append(("cfg%s dec" % name, w))

        w = os.path.join(cdir, "body")
        write_workdir(w, body_spec(cfg, exp["body"]), meta, shared=shared)
        runs.append(("cfg%s body" % name, w))

        if exp["old"] != exp["new"]:
            w = os.path.join(cdir, "l1")
            write_workdir(w, body_spec(cfg, "g_ink_attn_split_span_l1"),
                          meta, shared=shared)
            runs.append(("cfg%s l1" % name, w))

        manifest["configs"][name] = {
            "sha256_metadata": hashlib.sha256(meta).hexdigest(),
            "expected": exp,
        }

    # Negative control: config D with one q element perturbed by +0.5 (a
    # single mantissa bit would be below the gate's tolerance).
    cfgD = CONFIGS["D"]
    metaD = metadata_blob(cfgD["count"], cfgD["spans"], cfgD["lengths"],
                          cfgD["starts"], cfgD["rows"], cfgD["firsts"])
    qneg = bytearray(q)
    QNEG_IDX = 308  # flat f32 index: tok 0, head 2, dim 52
    qneg_orig = struct.unpack_from("<f", q, QNEG_IDX * 4)[0]
    struct.pack_into("<f", qneg, QNEG_IDX * 4, qneg_orig + 0.5)
    w = os.path.join(root, "Dneg", "body")
    write_workdir(w, body_spec(cfgD, "g_ink_attn_split_span_l1"), metaD,
                  qblob=bytes(qneg), shared=shared)
    runs.append(("Dneg body", w))
    manifest["Dneg"] = dict(perturbed_f32=QNEG_IDX, delta=0.5,
                            sha256_qneg=hashlib.sha256(bytes(qneg)).hexdigest())

    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    with open(os.path.join(root, "runs.txt"), "w") as f:
        for label, w in runs:
            f.write("%s\t%s\n" % (label, w))
    print("gen_matrix: %d runs under %s" % (len(runs), root))


if __name__ == "__main__":
    main()
