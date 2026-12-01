#!/usr/bin/env python3
"""Spangard card window: shapes, fixtures, oracle expectations, manifest.

Pre-registered shapes (README.md). Two geometries per shape:

  focused  — small arena (POOL=1600 positions/plane, BLOCKS=100 identity
             page map, layer 0), REAL inputs (the emulator matrix's shared
             blobs, seed-pinned): the oracle-exact output comparison.
  chain    — production geometry (blocks=12288, pool=65536 launch args,
             fulladv-style origins: valid ring pointers + r*PAGES+p page
             maps, arena = PAGED + rows*RING zero-filled), zero q/r/rel_bias
             inputs: the routed body executes the shape's walk-plan
             span-family launches (8, fslot 0..7) and its outputs are
             exactly known for zero inputs (pl = key count, pm = 0 or NEG,
             po = 0).

Fixtures are written as .npy (the loom-benchmark case dialect reads them
via check.file.read.npy). The manifest pins sha256 of every fixture, the
two programs, and the three kernel texts (identity between P0 and P1 for
the span pair is asserted at build).

usage: python3 shapes.py <fixtures_dir>
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_matrix import (SEED, POOL, BLOCKS, T_MAX, INIT,  # noqa: E402
                        f32_stream, e4m3_stream, metadata_blob)
from oracle import NEG, e4m3_decode, reference  # noqa: E402

NEG_F32 = np.float32(float(NEG))
FILL = np.float32(struct.unpack("<f", b"\x37\x37\x37\x37")[0])

# ---------------------------------------------------------------- shapes
# S1 = emulator config A, S2 = E, S5 = F, S6 = D (starts aligned to D so the
# card write-back cross-checks the emulator gate's oracle data directly).
SHAPES = {
    "S1": dict(spans=2, count=1, lengths=[2, 0], starts=[64, 128],
               rows=[0, 1], firsts=[0, 2], t=2, new=0, old=1,
               note="the production [2,0] refutation (new:general, old:L1)"),
    "S2": dict(spans=2, count=2, lengths=[1, 1], starts=[32, 40],
               rows=[0, 1], firsts=[0, 1], t=2, new=1, old=1,
               note="the [1,1] control (both guards: L1)"),
    "S3": dict(spans=16, count=16, lengths=[1] * 16,
               starts=list(range(0, 16 * 16, 16)), rows=list(range(16)),
               firsts=list(range(16)), t=16, new=1, old=1,
               note="all-equal t=16 control (kernel-level; doc caps spans at 4)"),
    "S4": dict(spans=4, count=4, lengths=[4, 4, 4, 4],
               starts=[64, 128, 192, 256], rows=[0, 1, 2, 3],
               firsts=[0, 4, 8, 12], t=16, new=0, old=0,
               note="4-row t=16 all-equal-length parity (both guards: general)"),
    "S5": dict(spans=4, count=3, lengths=[2, 1, 1, 0],
               starts=[64, 128, 192, 256], rows=[0, 1, 2, 3],
               firsts=[0, 2, 3, 4], t=4, new=0, old=1,
               note="the emulator config F misroute (new:general, old:L1)"),
    "S6": dict(spans=4, count=4, lengths=[1, 1, 1, 1],
               starts=[256, 512, 1024, 1536], rows=[0, 1, 2, 3],
               firsts=[0, 1, 2, 3], t=4, new=1, old=1,
               note="production 4-row decode shape = emulator config D"),
}

# ---------------------------------------------------------------- geometry
# focused (small, real inputs)
F_POOL = POOL            # 1600 positions per plane
F_BLOCKS = BLOCKS        # 100 pages (16-position pages)
F_LAYER = 0
F_ARENA = 2 * F_POOL * 1024      # k plane + v plane, e4m3fn, 1024 B/position

# chain (production geometry, zero inputs) — fulladv window constants
C_T0 = 4
DEPTH = 124434
C_PAGES = (DEPTH + 15) // 16     # 7,778 pages touched per row
C_BLOCKS = 12288                 # map capacity per row (max blocks arg)
C_POOL = 65536                   # the command's pool launch arg
PLANES = 16
C_POOL_POS = 524288              # paged positions per plane in the arena
POS_BYTES = 1024
RING = 174227456                 # per-row ring: GDN state + 40 SWA layers
PAGED = PLANES * C_POOL_POS * POS_BYTES   # 8,589,934,592
C_FSL = 8                        # the plan's 8 span launches, fslot 0..7


def i64_to_i32(v):
    b = v.to_bytes(8, "little", signed=False)
    return (int.from_bytes(b[0:4], "little"), int.from_bytes(b[4:8], "little"))


def i32_array(u32):
    """Bit-exact i32 storage of uint32 values (Loom has no unsigned types;
    the origins records hold byte offsets that exceed int32 range for the
    16-row chain arenas)."""
    return u32.view(np.int32)


def chain_arena_bytes(rows_n):
    return PAGED + rows_n * RING


def focused_origins(rows_n):
    """5xi64 record per row (all zero: no GDN ring, no fork) + identity map.

    Word 4 of each record (the map origin) points at the row's identity
    page map: page p -> physical p (slot = p, < F_POOL). The span kernels
    read only record word 4 + the map (g_gdn_span/g_kv_offset8), never the
    ring pointers, so zero ring words are provably safe."""
    o = np.zeros(rows_n * 10 + rows_n * F_BLOCKS, dtype=np.uint32)
    for r in range(rows_n):
        o[r * 10 + 8], o[r * 10 + 9] = i64_to_i32(rows_n * 40 + r * F_BLOCKS * 4)
        o[rows_n * 10 + r * F_BLOCKS: rows_n * 10 + (r + 1) * F_BLOCKS] = \
            np.arange(F_BLOCKS, dtype=np.uint32)
    return i32_array(o)


def chain_origins(rows_n):
    """fulladv-style: ring pointers into the zero arena + r*C_PAGES+p maps.

    record r: [ring_rd, ring_wr, 0, 0, fork=999999999, map_origin],
    ring base = PAGED + r*RING (the arena's per-row ring region). Map r:
    page p -> physical r*C_PAGES + p (disjoint page sets; the slot math
    was card-validated in the fulladv window)."""
    o = np.zeros(rows_n * 10 + rows_n * C_BLOCKS, dtype=np.uint32)
    for r in range(rows_n):
        base = PAGED + r * RING
        rec = o[r * 10: (r + 1) * 10]
        rec[0], rec[1] = i64_to_i32(base)
        rec[2], rec[3] = i64_to_i32(base)
        rec[4], rec[5] = 0, 0
        rec[6], rec[7] = i64_to_i32(999999999)
        rec[8], rec[9] = i64_to_i32(rows_n * 40 + r * C_BLOCKS * 4)
        o[rows_n * 10 + r * C_BLOCKS: rows_n * 10 + (r + 1) * C_BLOCKS] = \
            (r * C_PAGES + np.arange(C_BLOCKS, dtype=np.uint32))
    return i32_array(o)


def expected_body(cfg, kernel, S_data):
    """(pm, pl, po) f32 fixtures: reference values inside the kernel's
    written mask, the 0x37 FILL outside it (the case pre-fill)."""
    written, pm, pl, po = reference(cfg, kernel, S_data)
    t = cfg["t"]
    pm = np.where(written, pm, np.float32(FILL)).astype(np.float32)
    pl = np.where(written, pl, np.float32(FILL)).astype(np.float32)
    po = np.where(written[..., None], po, np.float32(FILL)).astype(np.float32)
    return pm[:t], pl[:t], po[:t], written[:t]


def main():
    fx = os.path.abspath(sys.argv[1])
    os.makedirs(fx, exist_ok=True)
    manifest = {"seed": SEED, "init_fill_f32_bits": "0x37373737",
                "fill_f32": float(FILL), "shapes": {}, "files": {}}

    # shared real inputs (byte-identical to the emulator matrix's shared/
    # blobs: same SEED, same streams)
    q = np.frombuffer(f32_stream(SEED ^ 0x11, T_MAX * 24 * 128),
                      dtype=np.float32).reshape(T_MAX, 24, 128)
    r = np.frombuffer(f32_stream(SEED ^ 0x22, T_MAX * 24 * 16),
                      dtype=np.float32).reshape(T_MAX, 24, 16)
    rb = np.frombuffer(f32_stream(SEED ^ 0x33, 1024 * 16),
                       dtype=np.float32).reshape(1024, 16)
    arena_u8 = np.frombuffer(e4m3_stream(SEED ^ 0x44, F_ARENA),
                             dtype=np.uint8)
    for name, arr in (("q", q), ("r", r), ("rel_bias", rb),
                      ("arena_focused", arena_u8)):
        p = os.path.join(fx, f"shared_{name}.npy")
        np.save(p, arr)
        manifest["files"][f"shared_{name}.npy"] = hashlib.sha256(
            open(p, "rb").read()).hexdigest()

    # S_data for the oracle (focused geometry, real inputs)
    dec = np.vectorize(e4m3_decode, otypes=[np.float64])
    k = dec(arena_u8[:F_POOL * 1024].reshape(F_POOL, 8, 128))
    v = dec(arena_u8[F_POOL * 1024: 2 * F_POOL * 1024].reshape(F_POOL, 8, 128))
    S_real = dict(q=q.astype(np.float64), r=r.astype(np.float64),
                  rb=rb.astype(np.float64), k=k, v=v)
    # zero inputs (chain geometry expectation)
    S_zero = dict(q=np.zeros_like(S_real["q"]), r=np.zeros_like(S_real["r"]),
                  rb=np.zeros_like(S_real["rb"]), k=np.zeros_like(k),
                  v=np.zeros_like(v))

    for name, cfg in sorted(SHAPES.items()):
        sdir = os.path.join(fx, name)
        os.makedirs(sdir, exist_ok=True)
        rows_n = len(cfg["rows"])
        t = cfg["t"]
        meta = np.frombuffer(
            metadata_blob(cfg["count"], cfg["spans"], cfg["lengths"],
                          cfg["starts"], cfg["rows"], cfg["firsts"]),
            dtype=np.int32)
        # sanity: every token covered, positions in the focused pool
        pos_max = max(s + l for s, l in zip(cfg["starts"], cfg["lengths"]))
        assert pos_max <= F_POOL, (name, pos_max)
        assert max(cfg["rows"]) < 64

        files = {
            "meta": meta,
            "orig_focused": focused_origins(rows_n),
            "orig_chain": chain_origins(rows_n),
            "dec_exp": np.array([cfg["new"], cfg["old"]], dtype=np.int32),
        }
        for kernel, tag in (("general", "gen"), ("l1", "l1")):
            pm, pl, po, written = expected_body(cfg, kernel, S_real)
            files[f"exp_{tag}_pm"] = pm
            files[f"exp_{tag}_pl"] = pl
            files[f"exp_{tag}_po"] = po
            cpm, cpl, cpo, cwritten = expected_body(cfg, kernel, S_zero)
            files[f"exp_{tag}_c_pm"] = cpm
            files[f"exp_{tag}_c_pl"] = cpl
            files[f"exp_{tag}_c_po"] = cpo
            # zero-input expectation must be exact in f32 (integers/0/NEG)
            assert np.all(cpl[cwritten] == cpl[cwritten].astype(int)), name
            assert set(np.unique(cpm[cwritten])).issubset({0.0, float(NEG_F32)}), name
        for fname, arr in files.items():
            p = os.path.join(sdir, f"{name}_{fname}.npy")
            np.save(p, arr)
            manifest["files"][f"{name}/{name}_{fname}.npy"] = hashlib.sha256(
                open(p, "rb").read()).hexdigest()
        manifest["shapes"][name] = dict(cfg=cfg, rows_n=rows_n,
                                        arena_chain_bytes=chain_arena_bytes(rows_n))

    with open(os.path.join(fx, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("shapes: %d shapes, %d fixtures -> %s" %
          (len(SHAPES), len(manifest["files"]), fx))
    print("fill f32 repr:", repr(float(FILL)))
    print("neg f32 repr:", repr(float(NEG_F32)))


if __name__ == "__main__":
    main()
