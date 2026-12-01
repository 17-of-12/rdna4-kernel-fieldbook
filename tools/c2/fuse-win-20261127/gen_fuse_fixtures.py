#!/usr/bin/env python3
"""gen_fuse_fixtures.py — fixtures + bridge references for fuse-win-20261127.

Runs on [ci-host] (emulator bridge). Produces the flat fixture .npy set the card
checks read, plus the emulator-bridge byte-exact references for the NEW cases
(a16f, b16p, b16f). The existing ablation cases (a16p == fullfuse `apop`,
b4p == c2304 `b4p`) are reused byte-exact from their run dirs; this script
regenerates their inputs with the identical scheme and REFUSES on any byte
difference (generator-consistency proof).

Cases (geometry mirrors the ablation bridge specs one-for-one):

  FULL (Fusion A, t=16, RING_BASE=6 MiB, LAYER_STRIDE=79872, off_k=0, off_v=12288,
        arena 8 MiB, blocks=pool=512):
    a16f : t=16, start=0,   slot=5,  fslot=0, no dead, sentinel ring (NEW)
    a16p : t=16, start=100, slot=11, fslot=1, dead=(3,11), prevtoks
           == ablation fullfuse case `apop` (bridge-verified byte-identical)
  c2304 (Fusion B, slot=6, off_fp=52224, RING_LO=6822912, arena 8 MiB):
    b4p  : t=4,  start=100, dead=(2,),  prevtoks (== ablation `b4p`)
    b16p : t=16, start=100, dead=(2,),  prevtoks (NEW)
    b16f : t=16, start=0,   no dead,    sentinel ring (NEW)

Outputs under OUTDIR:
  fixtures/<case>_*.npy        (flat, case-prefixed - the card checks read
                                "fixtures/<fname>.npy" relative to the CWD)
  bridge/<case>/               (raw inputs + spec files + bridge outputs +
                                manifest, for the record)
  refs.json                    (sha256 of every reference + every input)

Usage: python3 gen_fuse_fixtures.py OUTDIR [--skip-bridge]
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FF = os.path.join(INK, "tools/c2/ablation/fullfuse")
CF = os.path.join(INK, "tools/c2/ablation/c2304fuse")
BRIDGE = os.path.join(INK, "..", "lean-kernel/scripts/rocjitsu-qual/loom-bridge/run_bridge.sh")
QUAL = "[user-home]/rocjitsu-[ci-host]"

MASK64 = (1 << 64) - 1
ARENA_BYTES = 8 * 1024 * 1024
LAYER_STRIDE = 79872
RING_BASE = 6 * 1024 * 1024
# ---- FULL geometry (gen_fullfuse_inputs.py, byte-identical scheme) --------
FF_SEED_BASE = 0xF015EED
FF_RING_BYTES = 3 * 1024 * 4
FF_POOL_BYTES = 512 * 1024
FF_SPANS, FF_BLOCKS, FF_POOL = 1, 512, 512
FF_OFF_K, FF_OFF_V = 0, 12288
# ---- c2304 geometry (gen_bridge2_inputs.py, byte-identical scheme) --------
CF_SEED_BASE = 0xC204F00D
CF_C = 2304
CF_SLOT, CF_OFF_FP = 6, 52224
CF_RING_LO = RING_BASE + CF_SLOT * LAYER_STRIDE + CF_OFF_FP
CF_SPANS = 1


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


def ff_seed(case, name):
    return (FF_SEED_BASE + zlib.crc32(("%s:%s" % (case, name)).encode())) & MASK64


def cf_seed(case, name):
    return (CF_SEED_BASE + zlib.crc32(("%s:%s" % (case, name)).encode())) & MASK64


def metadata(count, length, start, row, first, flags=0):
    header = struct.pack("<4i", count, 0, 0, 0)
    pkt = struct.pack("<9i", length, start, 0, row, first, 0, flags, 0, 0)
    return header + pkt * count


def ff_origins():
    rec = struct.pack("<5q", RING_BASE, RING_BASE, 0, -1, 40)
    mp = b"".join(struct.pack("<i", p) for p in range(FF_BLOCKS))
    return rec + mp


def cf_origins():
    return struct.pack("<5q", RING_BASE, RING_BASE, 0, -1, 0)


def info_row(pos, live, span):
    return struct.pack("<4i", 0, pos, live, span)


# ---------------------------------------------------------------------------
# case definitions
# ---------------------------------------------------------------------------
FF_CASES = {
    "a16f": dict(t=16, length=16, start=0, slot=5, fslot=0, dead=(),
                 fseed="a16f", ring="sentinel", new=True),
    "a16p": dict(t=16, length=16, start=100, slot=11, fslot=1, dead=(3, 11),
                 fseed="apop", ring="prevtoks", new=False,
                 reffrom=os.path.join(FF, "run/apop")),
}
CF_CASES = {
    "b4p":  dict(t=4, start=100, dead=(2,), fseed="b4p", ring="prevtoks", new=False,
                 reffrom=os.path.join(CF, "run/b4p")),
    "b16p": dict(t=16, start=100, dead=(2,), fseed="b16p", ring="prevtoks", new=True),
    "b16f": dict(t=16, start=0, dead=(), fseed="b16f", ring="sentinel", new=True),
}


def ff_ring_region(slot):
    base = RING_BASE + slot * LAYER_STRIDE
    return (base, base + FF_RING_BYTES), (base + FF_OFF_V, base + FF_OFF_V + FF_RING_BYTES)


def ff_arena(c):
    buf = bytearray(b"\x5A" * ARENA_BYTES)
    (klo, khi), (vlo, vhi) = ff_ring_region(c["slot"])
    if c["ring"] == "prevtoks":
        for r in range(3):
            tok = c["start"] - 3 + r
            kb = f32_stream(ff_seed(c["fseed"], "k_tok%d" % tok), 1024, 1.0, 2.0)
            vb = f32_stream(ff_seed(c["fseed"], "v_tok%d" % tok), 1024, 1.0, 2.0)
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


def cf_arena(c):
    buf = bytearray(b"\x5A" * ARENA_BYTES)
    lo = CF_RING_LO
    if c["ring"] == "prevtoks":
        for r in range(3):
            tok = c["start"] - 3 + r
            yb = f32_stream(cf_seed(c["fseed"], "y_tok%d" % tok), CF_C, 1.0, 2.0)
            buf[lo + r * 9216:lo + (r + 1) * 9216] = yb
    else:
        for r in range(3):
            for ch in range(CF_C):
                struct.pack_into("<f", buf, lo + (r * CF_C + ch) * 4,
                                 5.0 + 0.25 * r + 1e-4 * (ch % 997))
    return bytes(buf)


def ff_inputs(case, c, wd):
    t, start = c["t"], c["start"]
    fseed = c["fseed"]
    out = {}
    out["metadata.raw"] = metadata(FF_SPANS, c["length"], start, 0, 0)
    out["info.raw"] = b"".join(
        info_row(start + tok, 0 if tok in c["dead"] else 1, 0) for tok in range(t))
    out["origins.raw"] = ff_origins()
    out["arena0.raw"] = ff_arena(c)
    out["k_raw.raw"] = b"".join(
        f32_stream(ff_seed(fseed, "k_tok%d" % (start + tok)), 1024, 1.0, 2.0)
        for tok in range(t))
    out["v_raw.raw"] = b"".join(
        f32_stream(ff_seed(fseed, "v_tok%d" % (start + tok)), 1024, 1.0, 2.0)
        for tok in range(t))
    out["wk.raw"] = f32_stream(ff_seed(fseed, "wk"), 4096, -0.5, 0.5)
    out["wv.raw"] = f32_stream(ff_seed(fseed, "wv"), 4096, -0.5, 0.5)
    out["dyn_k.raw"] = b"".join(
        f32_stream(ff_seed(fseed, "dynk_tok%d" % tok), 32, -0.25, 0.25)
        for tok in range(t))
    out["dyn_v.raw"] = b"".join(
        f32_stream(ff_seed(fseed, "dynv_tok%d" % tok), 32, -0.25, 0.25)
        for tok in range(t))
    return out


def cf_inputs(case, c, wd):
    t, start = c["t"], c["start"]
    fseed = c["fseed"]
    out = {}
    out["metadata.raw"] = metadata(CF_SPANS, t, start, 0, 0)
    out["info.raw"] = b"".join(
        struct.pack("<4i", 0, start + tok, 0 if tok in c["dead"] else 1, 0)
        for tok in range(t))
    out["origins.raw"] = cf_origins()
    out["arena0.raw"] = cf_arena(c)
    out["y.raw"] = b"".join(
        f32_stream(cf_seed(fseed, "y_tok%d" % (start + tok)), CF_C, 1.0, 2.0)
        for tok in range(t))
    out["ffn_inp.raw"] = b"".join(
        f32_stream(cf_seed(fseed, "ffn_tok%d" % (start + tok)), CF_C, 1.0, 2.0)
        for tok in range(t))
    out["fpconv.raw"] = f32_stream(cf_seed(fseed, "fpconv"), 4 * CF_C, -0.5, 0.5)
    return out


def check_same(got, refpath, label):
    want = open(refpath, "rb").read()
    if got != want:
        sys.exit(f"REFUSING: regenerated {label} != ablation bridge input "
                 f"{refpath} (the generators diverged; no fixture may be built)")
    print(f"  [consistency] {label} byte-identical to {os.path.basename(refpath)} "
          f"({len(want)} B)")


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


def run_bridge(wd, specname, timeout=300):
    spec = os.path.join(wd, specname)
    env = dict(os.environ, QUAL=QUAL)
    r = subprocess.run(["bash", BRIDGE, wd, spec, str(timeout)], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"REFUSING: bridge run {specname} failed rc={r.returncode}\n"
                 f"{r.stderr[-2000:]}")


def write_specs_ff(wd, H, c):
    """Base 5-launch + fused 2-launch spec files (identical to
    gen_fullfuse_inputs.py, same file names)."""
    t, slot, fslot = c["t"], c["slot"], c["fslot"]

    def spec(name, hsaco, kernel, grid, args):
        json.dump({"hsaco": hsaco, "kernel": kernel, "grid": grid,
                   "block": [256, 1, 1], "args": args},
                  open(os.path.join(wd, name), "w"), indent=2)

    spec("spec_base_dyn_k.json", f"{H}/dyn.hsaco", "g_ink_sconv_dyn_c1024",
         [t, 4, 1],
         [idx(t), idx(FF_SPANS), idx(slot), idx(FF_OFF_K),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "k_raw.raw"), buf("input", "wk.raw"),
          buf("input", "dyn_k.raw"),
          buf("output", "k_scratch.raw", size=t * 4096, init=0x5A)])
    spec("spec_base_commit_k.json", f"{H}/commit16.hsaco",
         "g_ink_sconv_commit_c1024", [FF_SPANS, 4, 1],
         [idx(t), idx(FF_SPANS), idx(slot), idx(FF_OFF_K),
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_ck.raw"),
          buf("input", "k_raw.raw")])
    spec("spec_base_dyn_v.json", f"{H}/dyn.hsaco", "g_ink_sconv_dyn_c1024",
         [t, 4, 1],
         [idx(t), idx(FF_SPANS), idx(slot), idx(FF_OFF_V),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena_ck.raw"),
          buf("input", "v_raw.raw"), buf("input", "wv.raw"),
          buf("input", "dyn_v.raw"),
          buf("output", "v_scratch.raw", size=t * 4096, init=0x5A)])
    spec("spec_base_commit_v.json", f"{H}/commit16.hsaco",
         "g_ink_sconv_commit_c1024", [FF_SPANS, 4, 1],
         [idx(t), idx(FF_SPANS), idx(slot), idx(FF_OFF_V),
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena_ck.raw", file_out="arena_cv.raw"),
          buf("input", "v_raw.raw")])
    spec("spec_base_store.json", f"{H}/store.hsaco", "g_ink_kv_prep_store",
         [t, 1, 1],
         [idx(t), idx(FF_BLOCKS), idx(FF_POOL), idx(fslot),
          buf("input", "info.raw"), buf("input", "origins.raw"),
          buf("input", "k_scratch.raw"), buf("input", "v_scratch.raw"),
          buf("rw", "arena_cv.raw", file_out="arena_base.raw")])
    spec("spec_fused_A.json", f"{H}/fusedA.hsaco",
         "g_ink_sconvt_dyn_kv_prep_store", [t, 1, 1],
         [idx(t), idx(FF_SPANS), idx(FF_BLOCKS), idx(FF_POOL), idx(slot),
          idx(fslot), idx(FF_OFF_K), idx(FF_OFF_V),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"),
          buf("rw", "arena0.raw", file_out="arena_f1.raw"),
          buf("input", "k_raw.raw"), buf("input", "v_raw.raw"),
          buf("input", "wk.raw"), buf("input", "wv.raw"),
          buf("input", "dyn_k.raw"), buf("input", "dyn_v.raw")])
    spec("spec_fused_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_kv_c1024", [FF_SPANS, 8, 1],
         [idx(t), idx(FF_SPANS), idx(slot), idx(FF_OFF_K), idx(FF_OFF_V),
          buf("input", "metadata.raw"), buf("input", "origins.raw"),
          buf("rw", "arena_f1.raw", file_out="arena_fused.raw"),
          buf("input", "k_raw.raw"), buf("input", "v_raw.raw")])


def write_specs_cf(wd, H, c):
    t = c["t"]
    sizes = t * 9216

    def spec(name, hsaco, kernel, grid, args):
        json.dump({"hsaco": hsaco, "kernel": kernel, "grid": grid,
                   "block": [256, 1, 1], "args": args},
                  open(os.path.join(wd, name), "w"), indent=2)

    commit = [idx(t), idx(CF_SPANS), idx(CF_SLOT), idx(CF_OFF_FP),
              buf("input", "metadata.raw"), buf("input", "origins.raw")]
    spec("spec_base_stat.json", f"{H}/stat.hsaco", "g_ink_sconv_stat_c2304",
         [t, 9, 1],
         [idx(t), idx(CF_SPANS), idx(CF_SLOT), idx(CF_OFF_FP),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "y.raw"), buf("input", "fpconv.raw"),
          buf("output", "y2.raw", size=sizes, init=0x5A)])
    spec("spec_base_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c2304", [CF_SPANS, 9, 1],
         commit + [buf("rw", "arena0.raw", file_out="arena_c.raw"),
                   buf("input", "y.raw")])
    spec("spec_base_add.json", f"{H}/add.hsaco", "g_ink_add", [t, 3, 1],
         [idx(t), buf("input", "ffn_inp.raw"), buf("input", "y2.raw"),
          buf("output", "x_base.raw", size=sizes, init=0x5A)])
    spec("spec_fused_B.json", f"{H}/fusedB.hsaco",
         "g_ink_sconvt_stat_add_c2304", [t, 9, 1],
         [idx(t), idx(CF_SPANS), idx(CF_SLOT), idx(CF_OFF_FP),
          buf("input", "metadata.raw"), buf("input", "info.raw"),
          buf("input", "origins.raw"), buf("input", "arena0.raw"),
          buf("input", "y.raw"), buf("input", "fpconv.raw"),
          buf("input", "ffn_inp.raw"),
          buf("output", "x_fused.raw", size=sizes, init=0x5A)])
    spec("spec_fused_commit.json", f"{H}/commit.hsaco",
         "g_ink_sconv_commit_c2304", [CF_SPANS, 9, 1],
         commit + [buf("rw", "arena0.raw", file_out="arena_fused.raw"),
                   buf("input", "y.raw")])


def byte_same(a, b, label):
    if open(a, "rb").read() != open(b, "rb").read():
        sys.exit(f"REFUSING: bridge oracle FAILED for {label}: {a} != {b} "
                 f"- do not build fixtures for a wrong kernel")
    print(f"  [oracle] {label}: BYTE-IDENTICAL ({os.path.basename(a)} == "
          f"{os.path.basename(b)})")


def npy(fixdir, name, arr):
    np.save(os.path.join(fixdir, f"{name}.npy"), arr)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--skip-bridge", action="store_true",
                    help="skip new-case bridge runs (inputs/npy only)")
    args = ap.parse_args()
    W = os.path.abspath(args.outdir)
    fixdir = os.path.join(W, "fixtures")
    bdir = os.path.join(W, "bridge")
    os.makedirs(fixdir, exist_ok=True)
    os.makedirs(bdir, exist_ok=True)

    # HSACOs: copy the ablation-compiled set into the window (pinned in pins).
    hsd = os.path.join(W, "hsaco")
    if not os.path.isdir(os.path.join(hsd, "ff")):
        os.makedirs(os.path.join(hsd, "ff"), exist_ok=True)
        os.makedirs(os.path.join(hsd, "cf"), exist_ok=True)
        for f in os.listdir(os.path.join(FF, "run/hsaco")):
            shutil.copy2(os.path.join(FF, "run/hsaco", f),
                         os.path.join(hsd, "ff", f))
        for f in os.listdir(os.path.join(CF, "run/hsaco")):
            shutil.copy2(os.path.join(CF, "run/hsaco", f),
                         os.path.join(hsd, "cf", f))

    refs = {}
    refs["hsaco"] = {}
    for sub in ("ff", "cf"):
        for f in sorted(os.listdir(os.path.join(hsd, sub))):
            if f.endswith(".hsaco"):
                refs["hsaco"][f"{sub}/{f}"] = sha(
                    open(os.path.join(hsd, sub, f), "rb").read())

    # ------------------------------------------------------------------ FULL
    for case, c in FF_CASES.items():
        if c is None:
            continue
        wd = os.path.join(bdir, case)
        os.makedirs(wd, exist_ok=True)
        print(f"[{case}] t={c['t']} start={c['start']} slot={c['slot']} "
              f"fslot={c['fslot']} dead={c['dead']} ring={c['ring']}")
        inputs = ff_inputs(case, c, wd)
        for name, data in inputs.items():
            with open(os.path.join(wd, name), "wb") as f:
                f.write(data)
            refs[f"{case}/{name}"] = sha(data)
        if not c["new"]:
            for name in ("metadata.raw", "info.raw", "origins.raw",
                         "arena0.raw", "k_raw.raw", "v_raw.raw", "wk.raw",
                         "wv.raw", "dyn_k.raw", "dyn_v.raw"):
                check_same(inputs[name],
                           os.path.join(c["reffrom"], name), f"{case}/{name}")
        if c["new"]:
            write_specs_ff(wd, hsd + "/ff", c)
            if not args.skip_bridge:
                for s in ("spec_base_dyn_k.json", "spec_base_commit_k.json",
                          "spec_base_dyn_v.json", "spec_base_commit_v.json",
                          "spec_base_store.json", "spec_fused_A.json",
                          "spec_fused_commit.json"):
                    run_bridge(wd, s)
                byte_same(os.path.join(wd, "arena_base.raw"),
                          os.path.join(wd, "arena_fused.raw"), case)
            ref_arena = os.path.join(wd, "arena_fused.raw")
        else:
            ref_arena = os.path.join(c["reffrom"], "arena_fused.raw")
            base_arena = os.path.join(c["reffrom"], "arena_base.raw")
            byte_same(base_arena, ref_arena, f"{case} (recorded bridge)")
        t = c["t"]
        # inputs were verified byte-identical to the ablation run dir for
        # non-new cases, so reading from wd is safe for both.
        npy(fixdir, f"fuse_{case}_meta",
            np.frombuffer(inputs["metadata.raw"], dtype=np.int32).copy())
        npy(fixdir, f"fuse_{case}_info",
            np.frombuffer(inputs["info.raw"], dtype=np.int32).reshape(t, 4))
        npy(fixdir, f"fuse_{case}_orig",
            np.frombuffer(inputs["origins.raw"], dtype=np.int32).copy())
        npy(fixdir, f"fuse_{case}_arena",
            np.frombuffer(inputs["arena0.raw"], dtype=np.int8).copy())
        npy(fixdir, f"fuse_{case}_kraw",
            np.frombuffer(inputs["k_raw.raw"], dtype=np.float32).reshape(t, 1024))
        npy(fixdir, f"fuse_{case}_vraw",
            np.frombuffer(inputs["v_raw.raw"], dtype=np.float32).reshape(t, 1024))
        npy(fixdir, f"fuse_{case}_wk",
            np.frombuffer(inputs["wk.raw"], dtype=np.int8).copy())
        npy(fixdir, f"fuse_{case}_wv",
            np.frombuffer(inputs["wv.raw"], dtype=np.int8).copy())
        npy(fixdir, f"fuse_{case}_dynk",
            np.frombuffer(inputs["dyn_k.raw"], dtype=np.float32).reshape(t, 32))
        npy(fixdir, f"fuse_{case}_dynv",
            np.frombuffer(inputs["dyn_v.raw"], dtype=np.float32).reshape(t, 32))
        ra = np.frombuffer(open(ref_arena, "rb").read(), dtype=np.int8).copy()
        npy(fixdir, f"fuse_{case}_ref_arena", ra)
        refs[f"{case}/ref_arena"] = sha(open(ref_arena, "rb").read())
        json.dump({"case": case, "t": t, "slot": c["slot"], "fslot": c["fslot"],
                   "start": c["start"], "dead": list(c["dead"]),
                   "new": c["new"],
                   "ref_from": (c.get("reffrom") if not c["new"] else wd)},
                  open(os.path.join(wd, "manifest.json"), "w"), indent=2)

    # ---------------------------------------------------------------- c2304
    for case, c in CF_CASES.items():
        wd = os.path.join(bdir, case)
        os.makedirs(wd, exist_ok=True)
        print(f"[{case}] t={c['t']} start={c['start']} dead={c['dead']} "
              f"ring={c['ring']}")
        inputs = cf_inputs(case, c, wd)
        for name, data in inputs.items():
            with open(os.path.join(wd, name), "wb") as f:
                f.write(data)
            refs[f"{case}/{name}"] = sha(data)
        if not c["new"]:
            for name in ("metadata.raw", "info.raw", "origins.raw",
                         "arena0.raw", "y.raw", "ffn_inp.raw", "fpconv.raw"):
                check_same(inputs[name],
                           os.path.join(c["reffrom"], name), f"{case}/{name}")
        if c["new"]:
            write_specs_cf(wd, hsd + "/cf", c)
            if not args.skip_bridge:
                for s in ("spec_base_stat.json", "spec_base_commit.json",
                          "spec_base_add.json", "spec_fused_B.json",
                          "spec_fused_commit.json"):
                    run_bridge(wd, s)
                byte_same(os.path.join(wd, "x_base.raw"),
                          os.path.join(wd, "x_fused.raw"), case + "/x")
                byte_same(os.path.join(wd, "arena_c.raw"),
                          os.path.join(wd, "arena_fused.raw"), case + "/arena")
            ref_x = os.path.join(wd, "x_fused.raw")
            ref_arena = os.path.join(wd, "arena_fused.raw")
        else:
            ref_x = os.path.join(c["reffrom"], "x_fused.raw")
            ref_arena = os.path.join(c["reffrom"], "arena_fused.raw")
            byte_same(os.path.join(c["reffrom"], "x_base.raw"), ref_x,
                      f"{case}/x (recorded bridge)")
            byte_same(os.path.join(c["reffrom"], "arena_c.raw"), ref_arena,
                      f"{case}/arena (recorded bridge)")
        t = c["t"]
        npy(fixdir, f"fuse_{case}_meta",
            np.frombuffer(inputs["metadata.raw"], dtype=np.int32).copy())
        npy(fixdir, f"fuse_{case}_info",
            np.frombuffer(inputs["info.raw"], dtype=np.int32).reshape(t, 4))
        npy(fixdir, f"fuse_{case}_orig",
            np.frombuffer(inputs["origins.raw"], dtype=np.int32).copy())
        npy(fixdir, f"fuse_{case}_arena",
            np.frombuffer(inputs["arena0.raw"], dtype=np.int8).copy())
        npy(fixdir, f"fuse_{case}_y",
            np.frombuffer(inputs["y.raw"], dtype=np.float32).reshape(t, CF_C))
        npy(fixdir, f"fuse_{case}_ffn",
            np.frombuffer(inputs["ffn_inp.raw"], dtype=np.float32).reshape(t, CF_C))
        npy(fixdir, f"fuse_{case}_fpconv",
            np.frombuffer(inputs["fpconv.raw"], dtype=np.int8).copy())
        npy(fixdir, f"fuse_{case}_ref_x",
            np.frombuffer(open(ref_x, "rb").read(), dtype=np.float32).reshape(t, CF_C))
        npy(fixdir, f"fuse_{case}_ref_arena",
            np.frombuffer(open(ref_arena, "rb").read(), dtype=np.int8).copy())
        refs[f"{case}/ref_x"] = sha(open(ref_x, "rb").read())
        refs[f"{case}/ref_arena"] = sha(open(ref_arena, "rb").read())
        json.dump({"case": case, "t": t, "slot": CF_SLOT, "off_fp": CF_OFF_FP,
                   "start": c["start"], "dead": list(c["dead"]),
                   "new": c["new"],
                   "ref_from": (c.get("reffrom") if not c["new"] else wd)},
                  open(os.path.join(wd, "manifest.json"), "w"), indent=2)

    with open(os.path.join(W, "refs.json"), "w") as f:
        json.dump(refs, f, indent=2)
    print(f"wrote {len(os.listdir(fixdir))} fixture files in {fixdir}")
    print(f"wrote refs: {os.path.join(W, 'refs.json')}")


if __name__ == "__main__":
    main()
