#!/usr/bin/env python3
"""Deterministic inputs + per-step spec.json files for the sconv t-in-[2,63]
fused-vs-base bridge runs (see NOTES.md in this directory).

The base path for t in [2,63] in llm_advance (non-gemm branch) is:
    stat(k) -> commit(k) -> stat(v) -> commit(v) -> kv_prep_store_swa_ring
The fused variant (make_sconvt_fuse.py) is:
    g_ink_sconvt_swa_kv_prep_store -> g_ink_sconv_commit_kv_c1024

Geometry is the deployed one (guarded.loom line 53175ff):
    slot_0 = 0, off_k = 0, off_v = 12288, swa_off = 3833856 (layer stride
    79872 x 48), row 0, origins [read=0, write=0, fork=0].
    f32 k ring: arena[0 .. 12288)            (3 rows x 1024 x f32)
    f32 v ring: arena[12288 .. 24576)
    f16 k plane: arena[3833856 .. +2129920)  (1040 x 2048 B)
    f16 v plane: arena[3833856+2129920 .. +2129920)

Cases:
  pop    t=4, one span length=4 start=100 (populated ring, fresh=0,
         at_fork=0 so reader=writer); token 3 is DEAD (live=0) to cover the
         dead-token path (no f16 row, scratch row untouched).
  fresh  t=4, same span geometry but start=0 (fresh=1: ring taps are the
         zero path, ring is never read; commit overwrites all rows).
  t1     t=1, one span length=1 start=100: the deployed t==1 fused kernel
         (g_ink_sconv1_swa_kv_prep_store) vs the 5-launch base chain at
         t=1 - validates the bridge and the equivalence understanding.
  sc16fresh / sc16pop   t=16 (card-timing shape), one span length=16,
         all 16 tokens live, start=0 / start=183984 (depth 184,000,
         pos 183984..183999, ring-store rows 944..959). sc16pop's f32 ring
         rows hold the raw values of the three preceding tokens (183981..
         183983), so the stat taps and the commit row-rewrite see the real
         continuation state; sc16fresh's ring keeps the sentinel fill (the
         fresh path never reads it and commit overwrites all rows at
         length 16 >= 3). Both share one f32 input stream (fseed "sc16")
         so the only difference between the two is the span state. These
         two are also the card timing cases: --fixtures emits the npy
         card fixtures with the sc16_* names used by the check cases.

Values:
  k_raw / v_raw : splitmix64 f32 in [1, 2)   (same scheme as gen_swa_inputs)
  weights       : splitmix64 f32 in [-0.5, 0.5) (asymmetric, exercises the
                  tap/channel weight layout)
  f32 ring      : k rows 10..11, v rows 20..21 (sentinel ranges that cannot
                  collide with conv outputs; per-row + per-channel distinct)
  f16 planes    : 0x5A5A fill (untouched sentinel, finite)
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

MASK64 = (1 << 64) - 1
SEED_BASE = 0xC0A7116
BLOCK = 1 << 20

LAYER_STRIDE = 79872
OFF_K = 0
OFF_V = 12288
SWA_OFF = 3833856
RING_BYTES = 3 * 1024 * 4          # f32 ring, one of k/v
PLANE_BYTES = 1040 * 2048          # f16 ring plane
ARENA_BYTES = SWA_OFF + 2 * PLANE_BYTES
F32_K = (0, RING_BYTES)
F32_V = (OFF_V, OFF_V + RING_BYTES)
F16_K = (SWA_OFF, SWA_OFF + PLANE_BYTES)
F16_V = (SWA_OFF + PLANE_BYTES, SWA_OFF + 2 * PLANE_BYTES)

WEIGHT_BYTES = 1024 * 4 * 4        # 16384


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31))


def f32_stream(seed, n_f32, lo, hi):
    """n_f32 little-endian f32 values in [lo, hi) from splitmix64."""
    state = seed & MASK64
    out = bytearray(4 * n_f32)
    span = hi - lo
    for i in range(n_f32):
        state, z = splitmix64(state)
        struct.pack_into("<f", out, 4 * i, lo + ((z >> 40) / (1 << 24)) * span)
    return bytes(out)


def metadata(count, length, start, row, first, flags=0):
    header = struct.pack("<4i", count, 0, 0, 0)
    pkt = struct.pack("<9i", length, start, 0, row, first, 0, flags, 0, 0)
    return header + pkt * count


def origins(read, write, fork):
    return struct.pack("<5q", read, write, 0, fork, 0)


def arena_file(case, c):
    buf = bytearray(b"\x5A" * ARENA_BYTES)
    if c.get("ring") == "prevtoks":
        # continuation state: ring rows hold the raw values of the three
        # tokens preceding the span (token start-3+r in row r)
        for r in range(3):
            tok = c["start"] - 3 + r
            kb = f32_stream(seed_for(c["fseed"], "kring_tok%d" % tok),
                            1024, 1.0, 2.0)
            vb = f32_stream(seed_for(c["fseed"], "vring_tok%d" % tok),
                            1024, 1.0, 2.0)
            buf[F32_K[0] + r * 4096:F32_K[0] + (r + 1) * 4096] = kb
            buf[F32_V[0] + r * 4096:F32_V[0] + (r + 1) * 4096] = vb
    else:
        # f32 k ring sentinel rows: 10 + row*0.25 + channel*1e-4
        for r in range(3):
            for ch in range(1024):
                struct.pack_into("<f", buf, F32_K[0] + (r * 1024 + ch) * 4,
                                 10.0 + 0.25 * r + 1e-4 * (ch % 997))
        # f32 v ring sentinel rows: 20 + row*0.25 + channel*1e-4
        for r in range(3):
            for ch in range(1024):
                struct.pack_into("<f", buf, F32_V[0] + (r * 1024 + ch) * 4,
                                 20.0 + 0.25 * r + 1e-4 * (ch % 991))
    # f16 planes: 0x5A5A (already the fill)
    return bytes(buf)


def info_row(pos, live, span):
    return struct.pack("<4i", 0, pos, live, span)


CASES = {
    "pop": dict(t=4, length=4, start=100, first=0, row=0, dead=(3,)),
    "fresh": dict(t=4, length=4, start=0, first=0, row=0, dead=(3,)),
    "t1": dict(t=1, length=1, start=100, first=0, row=0, dead=()),
    # card timing shape (t=16, depth 184,000): see the module docstring
    "sc16fresh": dict(t=16, length=16, start=0, first=0, row=0, dead=(),
                      fseed="sc16"),
    "sc16pop": dict(t=16, length=16, start=183984, first=0, row=0, dead=(),
                    fseed="sc16", ring="prevtoks"),
}

SPANS = 1
SLOT = 0


def seed_for(case, name):
    return (SEED_BASE + zlib.crc32(("%s:%s" % (case, name)).encode())) & MASK64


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


def npy_write(path, fmt, shape, data):
    """Pure-python .npy v1.0 writer (no numpy needed; [gpu-host] has none)."""
    pre = b"\x93NUMPY\x01\x00"
    hdr = ("{'descr': '%s', 'fortran_order': False, 'shape': %r, }"
           % (fmt, shape))
    b = hdr.encode()
    p = (64 - ((len(pre) + 2 + len(b) + 1) % 64)) % 64
    b += b" " * p + b"\n"
    with open(path, "wb") as f:
        f.write(pre + struct.pack("<H", len(b)) + b + data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--hsaco-dir", default="hsaco",
                    help="directory holding <kernel>.hsaco (spec-relative)")
    ap.add_argument("--fixtures", metavar="DIR",
                    help="also emit the card npy fixtures (sc16_* cases only)")
    args = ap.parse_args()
    case = args.case
    c = CASES[case]
    t = c["t"]
    os.makedirs(args.workdir, exist_ok=True)
    fseed = c.get("fseed", case)

    hashes = {}
    hashes["metadata"] = write(args.workdir, "metadata.raw",
                               metadata(SPANS, c["length"], c["start"],
                                        c["row"], c["first"]))
    info = b"".join(
        info_row(c["start"] + tok, 0 if tok in c["dead"] else 1, 0)
        for tok in range(t))
    hashes["info"] = write(args.workdir, "info.raw", info)
    hashes["origins"] = write(args.workdir, "origins.raw", origins(0, 0, 0))
    hashes["arena"] = write(args.workdir, "arena0.raw", arena_file(case, c))
    hashes["k_raw"] = write(args.workdir, "k_raw.raw",
                            f32_stream(seed_for(fseed, "k_raw"), t * 1024, 1.0, 2.0))
    hashes["v_raw"] = write(args.workdir, "v_raw.raw",
                            f32_stream(seed_for(fseed, "v_raw"), t * 1024, 1.0, 2.0))
    hashes["wk"] = write(args.workdir, "wk.raw",
                         f32_stream(seed_for(fseed, "wk"), 4096, -0.5, 0.5))
    hashes["wv"] = write(args.workdir, "wv.raw",
                         f32_stream(seed_for(fseed, "wv"), 4096, -0.5, 0.5))
    hashes["k_conv"] = write(args.workdir, "k_conv.raw",
                             b"\x5A" * (t * 1024 * 4))
    hashes["v_conv"] = write(args.workdir, "v_conv.raw",
                             b"\x5A" * (t * 1024 * 4))

    if args.fixtures:
        if not case.startswith("sc16"):
            raise SystemExit("--fixtures only supports the sc16_* cases")
        v = case[4:]
        fd = args.fixtures
        os.makedirs(fd, exist_ok=True)

        def fx(name, fmt, shape, data):
            npy_write(os.path.join(fd, name), fmt, shape, data)
            print("fixture %-28s %s  sha256 %s" %
                  (name, shape, hashlib.sha256(data).hexdigest()[:16]))

        def raw(name):
            with open(os.path.join(args.workdir, name), "rb") as f:
                return f.read()

        fx("sc16_%s_meta.npy" % v, "<i4", (13,), raw("metadata.raw"))
        fx("sc16_%s_info.npy" % v, "<i4", (t, 4), raw("info.raw"))
        fx("sc16_orig.npy", "<i4", (10,), origins(0, 0, 0))
        fx("sc16_%s_arena.npy" % v, "<i1", (ARENA_BYTES,), raw("arena0.raw"))
        fx("sc16_kraw.npy", "<f4", (t, 1024), raw("k_raw.raw"))
        fx("sc16_vraw.npy", "<f4", (t, 1024), raw("v_raw.raw"))
        fx("sc16_wk.npy", "<i1", (WEIGHT_BYTES,), raw("wk.raw"))
        fx("sc16_wv.npy", "<i1", (WEIGHT_BYTES,), raw("wv.raw"))

    H = args.hsaco_dir.rstrip("/")

    # ---- base chain (5 launches) -------------------------------------
    # 1. stat k:  (t,4,1) x 256 ; out k_conv (arena untouched by stat)
    spec(args.workdir, "spec_base_stat_k.json", f"{H}/stat.hsaco",
         "g_ink_sconv_stat_c1024", [t, 4, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": OFF_K},
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "k_raw.raw"), buf("input", "wk.raw"),
          buf("output", "k_conv.raw", size=t * 1024 * 4, init=0x5A)])
    # 2. commit k: (spans,4,1) x 256 ; arena0 in, arena_ck out
    spec(args.workdir, "spec_base_commit_k.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c1024", [SPANS, 4, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": OFF_K},
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_ck.raw"),
          buf("input", "k_raw.raw")])
    # 3. stat v: out v_conv (arena passes through, unchanged)
    spec(args.workdir, "spec_base_stat_v.json", f"{H}/stat.hsaco",
         "g_ink_sconv_stat_c1024", [t, 4, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": OFF_V},
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena_ck.raw"),
          buf("input", "v_raw.raw"), buf("input", "wv.raw"),
          buf("output", "v_conv.raw", size=t * 1024 * 4, init=0x5A)])
    # 4. commit v: arena_ck in, arena_cv out
    spec(args.workdir, "spec_base_commit_v.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c1024", [SPANS, 4, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": OFF_V},
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena_ck.raw", file_out="arena_cv.raw"),
          buf("input", "v_raw.raw")])
    # 5. ring store: arena_cv + k_conv + v_conv -> arena_base
    spec(args.workdir, "spec_base_ring_store.json", f"{H}/ring_store.hsaco",
         "g_ink_kv_prep_store_swa_ring", [t, 1, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SWA_OFF},
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "k_conv.raw"),
          buf("input", "v_conv.raw"),
          buf("rw", "arena_cv.raw", file_out="arena_base.raw")])

    # ---- fused chain (2 launches) -------------------------------------
    # 1. A: arena0 + k_raw + v_raw + wk + wv -> arena_f1
    spec(args.workdir, "spec_fused_A.json", f"{H}/sconvt_A.hsaco",
         "g_ink_sconvt_swa_kv_prep_store", [t, 1, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": SWA_OFF},
          {"type": "index", "value": OFF_K}, {"type": "index", "value": OFF_V},
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_f1.raw"),
          buf("input", "k_raw.raw"), buf("input", "v_raw.raw"),
          buf("input", "wk.raw"), buf("input", "wv.raw")])
    # 2. B: arena_f1 + k_raw + v_raw -> arena_fused
    spec(args.workdir, "spec_fused_B.json", f"{H}/sconvt_B.hsaco",
         "g_ink_sconv_commit_kv_c1024", [SPANS, 8, 1], [256, 1, 1],
         [{"type": "index", "value": t}, {"type": "index", "value": SPANS},
          {"type": "index", "value": SLOT}, {"type": "index", "value": OFF_K},
          {"type": "index", "value": OFF_V},
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena_f1.raw", file_out="arena_fused.raw"),
          buf("input", "k_raw.raw"), buf("input", "v_raw.raw")])

    # ---- t1 case extra: the deployed t==1 fused kernel -----------------
    if case == "t1":
        spec(args.workdir, "spec_t1_fused.json", f"{H}/t1.hsaco",
             "g_ink_sconv1_swa_kv_prep_store", [1, 1, 1], [256, 1, 1],
             [{"type": "index", "value": SPANS},
              {"type": "index", "value": SLOT},
              {"type": "index", "value": SWA_OFF},
              {"type": "index", "value": OFF_K},
              {"type": "index", "value": OFF_V},
              buf("input", "metadata.raw"), buf("input", "info.raw"),
              buf("input", "origins.raw"),
              buf("rw", "arena0.raw", file_out="arena_t1.raw"),
              buf("input", "k_raw.raw"), buf("input", "v_raw.raw"),
              buf("input", "wk.raw"), buf("input", "wv.raw")])

    manifest = {"case": case, "t": t, "arena_bytes": ARENA_BYTES,
                "hashes": hashes}
    with open(os.path.join(args.workdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
