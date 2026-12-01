#!/usr/bin/env python3
"""Deterministic inputs + per-step spec.json files for the Fusion-B bridge
runs (c2304 3->2: stat+add fused). fullc2304 copy of
tools/c2/ablation/c2304fuse/gen_bridge2_inputs.py, unchanged except the
added t=16 cases b16p/b16f (card-window geometry). See run_reverify.sh.

The deployed SWA-step c2304 fp tail (e.g. step 6 of llm_advance - the
"add-bearing" tail; the 88 such tails are what make_c2304fuse.py fuses),
for t > 1 (non-gemm mode):

    base  : g_ink_sconv_stat_c2304 (y -> y2, 3-tap conv, *1/sqrt(5))
            g_ink_sconv_commit_c2304 (3-tap raw ring commit)
            g_ink_add (x = ffn_inp + y2, unconditional)     (3 launches)
    fused : g_ink_sconvt_stat_add_c2304 (stat+add in one)
            g_ink_sconv_commit_c2304                             (2 launches)
    t==1  : g_ink_sconv1_stat_add_c2304 (the deployed t1 twin:
            stat+add+commit in one kernel)                    (1 launch)

Geometry (deployed, bundle llm.bundle.loom, step 6, fp tail):
    ring slot (layer) 6, chan_off (off_fp) 52224, layer stride 79872:
    the per-slot layout is [c1024 k | c1024 v | c2304 ap | c2304 fp]
    with the fp ring = 3 x 2304 f32 = 27648 B at slot*79872 + 52224.
    Bridge arena: 8 MiB, 0x5A sentinel, origins reader/writer base
    = 6 MiB (the deployed value), so the fp ring sits at
    6291456 + 6*79872 + 52224 = 6822912 .. 6850560.

Cases (all single span, first = 0, row 0):
  b2f : t=2, start=0   (fresh: ring taps are the zero path)
  b4p : t=4, start=100 (populated ring: rows hold the raw y of tokens
        97..99 so the conv taps and the commit row-rewrite see a real
        continuation; token 2 is DEAD: stat writes 0 to y2/x, add_lv
        would skip - the non-lv chain adds 0, and the ring commit still
        shifts in the raw y of the dead token, exactly as deployed)
  b1p : t=1, start=100 (t==1 boundary: the deployed t1 twin is the
        third reference)

Values (splitmix64, same scheme as the siblings): y, ffn_inp in [1, 2)
per-token streams; fpconv weights in [-0.5, 0.5); ring prevtoks reuse
the exact per-token y values.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

MASK64 = (1 << 64) - 1
SEED_BASE = 0xC204F00D
C = 2304
SLOT = 6
OFF_FP = 52224
LAYER_STRIDE = 79872
RING_BYTES = 3 * C * 4
ORIGIN_BASE = 6 * 1024 * 1024
RING_OFF = SLOT * LAYER_STRIDE + OFF_FP      # 531456
RING_LO = ORIGIN_BASE + RING_OFF
ARENA_BYTES = 8 * 1024 * 1024
SPANS = 1


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31))


def f32_stream(seed, n_f32, lo, hi):
    state = seed & MASK64
    out = bytearray(4 * n_f32)
    span = hi - lo
    for i in range(n_f32):
        state, z = splitmix64(state)
        struct.pack_into("<f", out, 4 * i, lo + ((z >> 40) / (1 << 24)) * span)
    return bytes(out)


def seed_for(case, name):
    return (SEED_BASE + zlib.crc32(("%s:%s" % (case, name)).encode())) & MASK64


def metadata(length, start):
    header = struct.pack("<4i", SPANS, 0, 0, 0)
    pkt = struct.pack("<9i", length, start, 0, 0, 0, 0, 0, 0, 0)
    return header + pkt


def info_file(t, start, dead):
    return b"".join(
        struct.pack("<4i", 0, start + tok, 0 if tok in dead else 1, 0)
        for tok in range(t))


def origins_file():
    """5xi64 record (reader, writer, _, fork, _) - no map in the bundle
    g_gdn_slots. fork = -1 so at_fork is never true."""
    return struct.pack("<5q", ORIGIN_BASE, ORIGIN_BASE, 0, -1, 0)


def arena_file(case, c):
    buf = bytearray(b"\x5A" * ARENA_BYTES)
    if c.get("ring") == "prevtoks":
        for r in range(3):
            tok = c["start"] - 3 + r
            yb = f32_stream(seed_for(c["fseed"], "y_tok%d" % tok), C, 1.0, 2.0)
            buf[RING_LO + r * 9216:RING_LO + (r + 1) * 9216] = yb
    else:
        for r in range(3):
            for ch in range(C):
                struct.pack_into("<f", buf, RING_LO + (r * C + ch) * 4,
                                 5.0 + 0.25 * r + 1e-4 * (ch % 997))
    return bytes(buf)


CASES = {
    "b2f": dict(t=2, start=0, dead=(), fseed="b2f"),
    "b4p": dict(t=4, start=100, dead=(2,), fseed="b4p", ring="prevtoks"),
    "b1p": dict(t=1, start=100, dead=(), fseed="b1p", ring="prevtoks"),
    # fullc2304 re-verification additions: the t=16 decode-batch shapes
    # (geometry mirrors the fuse-win-20261127 card cases b16p/b16f,
    # gen_fuse_fixtures.py CF_CASES) - needed for the per-step emulator
    # counts at the card-window shape.
    "b16p": dict(t=16, start=100, dead=(2,), fseed="b16p", ring="prevtoks"),
    "b16f": dict(t=16, start=0, dead=(), fseed="b16f", ring="sentinel"),
}


def write(workdir, name, data):
    with open(os.path.join(workdir, name), "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def spec(workdir, name, hsaco, kernel, grid, block, args):
    spec = {"hsaco": hsaco, "kernel": kernel, "grid": grid,
            "block": block, "args": args}
    with open(os.path.join(workdir, name), "w") as f:
        json.dump(spec, f, indent=2)


def buf(role, fname, size=None, init=None, file_out=None):
    a = {"type": "buffer", "role": role, "file": fname}
    if size is not None:
        a["size_bytes"] = size
    if init is not None:
        a["init"] = init
    if file_out is not None:
        a["file_out"] = file_out
    return a


def idx(v):
    return {"type": "index", "value": v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--hsaco-dir", default="hsaco")
    args = ap.parse_args()
    c = CASES[args.case]
    t, start = c["t"], c["start"]
    fseed = c["fseed"]
    os.makedirs(args.workdir, exist_ok=True)
    H = args.hsaco_dir.rstrip("/")
    n_f32 = t * C
    sizes = t * 9216

    hashes = {}
    hashes["metadata"] = write(args.workdir, "metadata.raw",
                               metadata(t, start))
    hashes["info"] = write(args.workdir, "info.raw", info_file(t, start, c["dead"]))
    hashes["origins"] = write(args.workdir, "origins.raw", origins_file())
    hashes["arena"] = write(args.workdir, "arena0.raw", arena_file(args.case, c))
    y = b"".join(f32_stream(seed_for(fseed, "y_tok%d" % (start + tok)), C,
                            1.0, 2.0) for tok in range(t))
    ffn = b"".join(f32_stream(seed_for(fseed, "ffn_tok%d" % (start + tok)), C,
                              1.0, 2.0) for tok in range(t))
    hashes["y"] = write(args.workdir, "y.raw", y)
    hashes["ffn_inp"] = write(args.workdir, "ffn_inp.raw", ffn)
    hashes["fpconv"] = write(args.workdir, "fpconv.raw",
                             f32_stream(seed_for(fseed, "fpconv"), 4 * C,
                                        -0.5, 0.5))

    commit_args = (
        [idx(t), idx(SPANS), idx(SLOT), idx(OFF_FP)]
        + [buf("input", "metadata.raw"), buf("input", "origins.raw")]
    )

    # ---- base chain (3 launches, deployed order) ------------------------
    spec(args.workdir, "spec_base_stat.json", f"{H}/stat.hsaco",
         "g_ink_sconv_stat_c2304", [t, 9, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(SLOT), idx(OFF_FP),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "y.raw"), buf("input", "fpconv.raw"),
          buf("output", "y2.raw", size=sizes, init=0x5A)])
    spec(args.workdir, "spec_base_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c2304", [SPANS, 9, 1], [256, 1, 1],
         commit_args + [buf("rw", "arena0.raw", file_out="arena_c.raw"),
                        buf("input", "y.raw")])
    spec(args.workdir, "spec_base_add.json", f"{H}/add.hsaco",
         "g_ink_add", [t, 3, 1], [256, 1, 1],
         [idx(t), buf("input", "ffn_inp.raw"), buf("input", "y2.raw"),
          buf("output", "x_base.raw", size=sizes, init=0x5A)])

    # ---- fused chain (2 launches) ---------------------------------------
    spec(args.workdir, "spec_fused_B.json", f"{H}/fusedB.hsaco",
         "g_ink_sconvt_stat_add_c2304", [t, 9, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(SLOT), idx(OFF_FP),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"),
          buf("input", "arena0.raw"),
          buf("input", "y.raw"), buf("input", "fpconv.raw"),
          buf("input", "ffn_inp.raw"),
          buf("output", "x_fused.raw", size=sizes, init=0x5A)])
    spec(args.workdir, "spec_fused_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c2304", [SPANS, 9, 1], [256, 1, 1],
         commit_args + [buf("rw", "arena0.raw", file_out="arena_fused.raw"),
                        buf("input", "y.raw")])

    # ---- t1 case: the deployed t==1 twin (stat+add+commit in one) ------
    if t == 1:
        spec(args.workdir, "spec_t1.json", f"{H}/t1B.hsaco",
             "g_ink_sconv1_stat_add_c2304", [9, 1, 1], [256, 1, 1],
             [idx(SPANS), idx(SLOT), idx(OFF_FP),
              buf("input", "metadata.raw"), buf("input", "info.raw"),
              buf("input", "origins.raw"),
              buf("rw", "arena0.raw", file_out="arena_t1.raw"),
              buf("input", "y.raw"), buf("input", "fpconv.raw"),
              buf("input", "ffn_inp.raw"),
              buf("output", "x_t1.raw", size=sizes, init=0x5A)])

    manifest = {"case": args.case, "t": t, "start": start, "dead": list(c["dead"]),
                "slot": SLOT, "off_fp": OFF_FP,
                "ring_lo": RING_LO, "ring_bytes": RING_BYTES,
                "arena_bytes": ARENA_BYTES, "hashes": hashes}
    with open(os.path.join(args.workdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    sys.exit(main() or 0)
