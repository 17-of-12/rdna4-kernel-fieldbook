#!/usr/bin/env python3
"""Deterministic inputs + per-step spec.json files for the Fusion-A bridge
runs (FULL 5->2: dyn+store fused), see run_fullfuse_pair.sh / NOTES.md.

The deployed FULL-attention kv path (steps 5, 11, ..., 47 of llm_advance -
the only steps that use g_ink_sconv_dyn_c1024 + g_ink_kv_prep_store; the
other 40 steps are SWA) is, for t > 1:

    base  : dyn(k) -> dyn(v) -> kv_prep_store -> commit_kv     (4 launches)
    fused : g_ink_sconvt_dyn_kv_prep_store -> commit_kv        (2 launches)

(dyn writes the f32 conv scratch; store reads it, normalizes and truncates
to fp8 in the arena; the fused kernel does conv + normalize + fp8 store in
one per-token kernel. commit_kv - the 3-tap raw-history ring commit,
per-span grid - is shared by both chains, unchanged.)

Geometry (deployed, bundle llm.bundle.loom, step 5 / slot_5 / fslot_5):
    ring slot (layer) 5, kv pool slot (fslot) 0, off_k = 0,
    off_v = 12288, row 0, blocks = pool = 512 (bridge-sized; the deployed
    pool is 4096 - the kernels take it as a launch argument).
    f32 k ring : arena[RING_BASE + slot*79872 .. +12288)   (3x1024xf32)
    f32 v ring : arena[RING_BASE + slot*79872 + 12288 .. +12288)
    fp8 k plane: arena[fslot*2*POOL_BYTES .. +POOL_BYTES)  (POOL_BYTES=524288)
    fp8 v plane: arena[(fslot*2+1)*POOL_BYTES .. +POOL_BYTES)
    RING_BASE = 6 MiB (origins reader/writer base; keeps rings disjoint
    from the fp8 planes), arena = 8 MiB.

Cases (all single span, first = 0, row 0, map identity map[p]=p):
  afresh : t=4,  slot=5,  fslot=0, start=0   (fresh=1: ring taps are the
            zero path; ring never read; commit overwrites all rows)
  apop   : t=16, slot=11, fslot=1, start=100 (populated ring: rows hold
            the raw k/v of tokens start-3..start-1, so the conv taps and
            the commit row-rewrite see a real continuation; tokens 3 and
            11 are DEAD (live=0): no fp8 row, conv skipped)
  at1    : t=1,  slot=17, fslot=2, start=100 (t==1 boundary: the deployed
            t1 twin g_ink_sconv1_dyn_kv_prep_store is run as the control)

Values (splitmix64, same scheme as tools/c2/ablation/sconvt16):
  k_raw / v_raw : f32 in [1, 2), per-token stream (so the ring
                  "prevtoks" seeding reuses the exact per-token values)
  wk / wv       : f32 in [-0.5, 0.5) - [1024][4] (channel, tap)
  dyn_k / dyn_v : f32 in [-0.25, 0.25) - per token [8 heads][4 taps]
  f32 ring      : sentinel rows (10/20 + row*0.25 + ch*1e-4) or prevtoks
  fp8 planes    : 0x5A fill (untouched sentinel)
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

MASK64 = (1 << 64) - 1
SEED_BASE = 0xF015EED
LAYER_STRIDE = 79872
OFF_K = 0
OFF_V = 12288
RING_BYTES = 3 * 1024 * 4              # one f32 k or v ring
POOL_BYTES = 512 * 1024                # one fp8 plane (pool=512 slots x 1024 B)
RING_BASE = 6 * 1024 * 1024
ARENA_BYTES = 8 * 1024 * 1024
SPANS = 1
BLOCKS = 512
POOL = 512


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


def metadata(count, length, start, row, first, flags=0):
    header = struct.pack("<4i", count, 0, 0, 0)
    pkt = struct.pack("<9i", length, start, 0, row, first, 0, flags, 0, 0)
    return header + pkt * count


def origins_file():
    """5xi64 record (reader, writer, _, fork, map_origin) + 512 xi32 identity
    map at offset 40."""
    rec = struct.pack("<5q", RING_BASE, RING_BASE, 0, -1, 40)
    mp = b"".join(struct.pack("<i", p) for p in range(BLOCKS))
    return rec + mp


def info_row(pos, live, span):
    return struct.pack("<4i", 0, pos, live, span)


def ring_region(slot):
    base = RING_BASE + slot * LAYER_STRIDE
    return (base, base + RING_BYTES), (base + OFF_V, base + OFF_V + RING_BYTES)


def arena_file(case, c):
    buf = bytearray(b"\x5A" * ARENA_BYTES)
    (klo, khi), (vlo, vhi) = ring_region(c["slot"])
    if c.get("ring") == "prevtoks":
        for r in range(3):
            tok = c["start"] - 3 + r
            kb = f32_stream(seed_for(c["fseed"], "k_tok%d" % tok), 1024, 1.0, 2.0)
            vb = f32_stream(seed_for(c["fseed"], "v_tok%d" % tok), 1024, 1.0, 2.0)
            buf[klo + r * 4096:klo + (r + 1) * 4096] = kb
            buf[vlo + r * 4096:vlo + (r + 1) * 4096] = vb
    else:
        for r in range(3):
            for ch in range(1024):
                struct.pack_into("<f", buf, klo + (r * 1024 + ch) * 4,
                                 10.0 + 0.25 * r + 1e-4 * (ch % 997))
                struct.pack_into("<f", buf, vlo + (r * 1024 + ch) * 4,
                                 20.0 + 0.25 * r + 1e-4 * (ch % 991))
    return bytes(buf)


CASES = {
    "afresh": dict(t=4, length=4, start=0, slot=5, fslot=0, dead=(),
                   fseed="afresh"),
    "apop": dict(t=16, length=16, start=100, slot=11, fslot=1, dead=(3, 11),
                 fseed="apop", ring="prevtoks"),
    "at1": dict(t=1, length=1, start=100, slot=17, fslot=2, dead=(),
                fseed="at1", ring="prevtoks"),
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
    t, slot, fslot = c["t"], c["slot"], c["fslot"]
    fseed = c["fseed"]
    os.makedirs(args.workdir, exist_ok=True)
    H = args.hsaco_dir.rstrip("/")

    hashes = {}
    hashes["metadata"] = write(args.workdir, "metadata.raw",
                               metadata(SPANS, c["length"], c["start"], 0, 0))
    info = b"".join(
        info_row(c["start"] + tok, 0 if tok in c["dead"] else 1, 0)
        for tok in range(t))
    hashes["info"] = write(args.workdir, "info.raw", info)
    hashes["origins"] = write(args.workdir, "origins.raw", origins_file())
    hashes["arena"] = write(args.workdir, "arena0.raw", arena_file(args.case, c))
    kraw = b"".join(f32_stream(seed_for(fseed, "k_tok%d" % (c["start"] + tok)),
                               1024, 1.0, 2.0) for tok in range(t))
    vraw = b"".join(f32_stream(seed_for(fseed, "v_tok%d" % (c["start"] + tok)),
                               1024, 1.0, 2.0) for tok in range(t))
    hashes["k_raw"] = write(args.workdir, "k_raw.raw", kraw)
    hashes["v_raw"] = write(args.workdir, "v_raw.raw", vraw)
    hashes["wk"] = write(args.workdir, "wk.raw",
                         f32_stream(seed_for(fseed, "wk"), 4096, -0.5, 0.5))
    hashes["wv"] = write(args.workdir, "wv.raw",
                         f32_stream(seed_for(fseed, "wv"), 4096, -0.5, 0.5))
    dynk = b"".join(f32_stream(seed_for(fseed, "dynk_tok%d" % tok), 32,
                               -0.25, 0.25) for tok in range(t))
    dynv = b"".join(f32_stream(seed_for(fseed, "dynv_tok%d" % tok), 32,
                               -0.25, 0.25) for tok in range(t))
    hashes["dyn_k"] = write(args.workdir, "dyn_k.raw", dynk)
    hashes["dyn_v"] = write(args.workdir, "dyn_v.raw", dynv)

    commit_args = (
        [idx(t), idx(SPANS), idx(slot), idx(OFF_K), idx(OFF_V)]
        + [buf("input", "metadata.raw"), buf("input", "origins.raw")]
    )

    # ---- base chain (5 launches, deployed order) ------------------------
    spec(args.workdir, "spec_base_dyn_k.json", f"{H}/dyn.hsaco",
         "g_ink_sconv_dyn_c1024", [t, 4, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(slot), idx(OFF_K),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "k_raw.raw"), buf("input", "wk.raw"),
          buf("input", "dyn_k.raw"),
          buf("output", "k_scratch.raw", size=t * 4096, init=0x5A)])
    spec(args.workdir, "spec_base_commit_k.json", f"{H}/commit16.hsaco",
         "g_ink_sconv_commit_c1024", [SPANS, 4, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(slot), idx(OFF_K),
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_ck.raw"),
          buf("input", "k_raw.raw")])
    spec(args.workdir, "spec_base_dyn_v.json", f"{H}/dyn.hsaco",
         "g_ink_sconv_dyn_c1024", [t, 4, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(slot), idx(OFF_V),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena_ck.raw"),
          buf("input", "v_raw.raw"), buf("input", "wv.raw"),
          buf("input", "dyn_v.raw"),
          buf("output", "v_scratch.raw", size=t * 4096, init=0x5A)])
    spec(args.workdir, "spec_base_commit_v.json", f"{H}/commit16.hsaco",
         "g_ink_sconv_commit_c1024", [SPANS, 4, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(slot), idx(OFF_V),
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena_ck.raw", file_out="arena_cv.raw"),
          buf("input", "v_raw.raw")])
    spec(args.workdir, "spec_base_store.json", f"{H}/store.hsaco",
         "g_ink_kv_prep_store", [t, 1, 1], [256, 1, 1],
         [idx(t), idx(BLOCKS), idx(POOL), idx(fslot),
          buf("input", "info.raw"), buf("input", "origins.raw"),
          buf("input", "k_scratch.raw"), buf("input", "v_scratch.raw"),
          buf("rw", "arena_cv.raw", file_out="arena_base.raw")])

    # ---- fused chain (2 launches) --------------------------------------
    spec(args.workdir, "spec_fused_A.json", f"{H}/fusedA.hsaco",
         "g_ink_sconvt_dyn_kv_prep_store", [t, 1, 1], [256, 1, 1],
         [idx(t), idx(SPANS), idx(BLOCKS), idx(POOL), idx(slot), idx(fslot),
          idx(OFF_K), idx(OFF_V),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_f1.raw"),
          buf("input", "k_raw.raw"), buf("input", "v_raw.raw"),
          buf("input", "wk.raw"), buf("input", "wv.raw"),
          buf("input", "dyn_k.raw"), buf("input", "dyn_v.raw")])
    spec(args.workdir, "spec_fused_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_kv_c1024", [SPANS, 8, 1], [256, 1, 1],
         commit_args + [buf("rw", "arena_f1.raw", file_out="arena_fused.raw"),
                        buf("input", "k_raw.raw"), buf("input", "v_raw.raw")])

    # ---- t1 case: the deployed t==1 twin (dyn+commit+store in one) -----
    if c["t"] == 1:
        spec(args.workdir, "spec_t1.json", f"{H}/t1A.hsaco",
             "g_ink_sconv1_dyn_kv_prep_store", [1, 1, 1], [256, 1, 1],
             [idx(SPANS), idx(BLOCKS), idx(POOL), idx(slot), idx(fslot),
              idx(OFF_K), idx(OFF_V),
              buf("input", "metadata.raw"), buf("input", "info.raw"),
              buf("input", "origins.raw"),
              buf("rw", "arena0.raw", file_out="arena_t1.raw"),
              buf("input", "k_raw.raw"), buf("input", "v_raw.raw"),
              buf("input", "wk.raw"), buf("input", "wv.raw"),
              buf("input", "dyn_k.raw"), buf("input", "dyn_v.raw")])

    manifest = {"case": args.case, "t": t, "slot": slot, "fslot": fslot,
                "start": c["start"], "dead": list(c["dead"]),
                "arena_bytes": ARENA_BYTES, "hashes": hashes}
    with open(os.path.join(args.workdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
