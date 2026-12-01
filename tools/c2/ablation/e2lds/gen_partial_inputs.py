#!/usr/bin/env python3
"""Deterministic inputs (and spec.json) for the E2 census runs.

Usage:
    python3 gen_partial_inputs.py <workdir> <tokens>
        [--spec spec.json] [--hsaco kernel.hsaco]

Kernel: g_ink_attention_flash2_partial_rdna4 (deployed program
llm.fullc2304.loom, sha 9bcdfe186111f89a...; the E2 variant llm.e2lds.loom
carries the identical body modulo two LDS-size literals, so one fixture
serves both).

Shape: identity self-prefill at t tokens (the kernel's own assumption
range is tokens in [16, 8192], multiple of 16):

  launch args:  tokens=t, layer=0, sliding=0, context=t, pool=t
  grid:         [t/4, 8, 1]   (4*t/16 query blocks x 8 kv workgroups)
  block:        [96, 1, 1]    (3 waves x 32 lanes)

Buffers (from the kernel's buffer.view declarations, llm.fullc2304.loom
29074-31243):

  q         [t]x24x8x16xf32   per-token Q rows (24 heads x 128 dims)
  r         [t]x24x16xf32     rotary/recurrent rows
  rel_bias  1024x16xf32       position-difference bias table (shared)
  sinks     [t]x24xf32        0.0 (m_init = sink)
  gate      [t]x3072xf32      1.0 (identity gate)
  info      [t]x4xi32         (row=0, pos=i, live=1, 0)
  tiles     [t]xi32           tiles[t/2] = t/16 (listed_count);
                              tiles[t/2+1+b] = 16*b for every grid block b
  origins   5xi64 record for row 0, field 4 = map_origin = 40, then
            an identity page map [blocks]xi32, blocks = t/16
            (g_kv_offset8: llm.fullc2304.loom:37-66)
  arena     2 planes x t x 1024 B fp8 e4m3: K plane 0..t*1024-1,
            V plane t*1024..2*t*1024-1; each position record is
            8 kv heads x 128 dims x 1 B
  out       [t]x3072xf32      output (init 0x5A so untouched bytes are
                              deterministic)

Values are deterministic splitmix64 streams (seed fixed per shape and
buffer name), finite in a small range so the exp()/f16 arithmetic stays
well behaved. The arena avoids the e4m3 NaN encodings (0x7F/0xFF).
The gate is a base-vs-variant comparison on identical inputs; semantic
attention correctness is not what this fixture is for.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import zlib

MASK64 = (1 << 64) - 1
SEED_BASE = 0xE2C0D3A5
BLOCK = 1 << 20  # 1 MiB


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31))


def f32_block(seed, lo=-0.5, hi=0.5):
    """1 MiB of finite f32 values in [lo, hi) from a splitmix64 stream."""
    state = seed & MASK64
    out = bytearray(BLOCK)
    i = 0
    while i < BLOCK:
        state, z = splitmix64(state)
        struct.pack_into("<f", out, i, lo + (hi - lo) * ((z >> 40) & 0xFFFFFF) / 16777216.0)
        i += 4
    return bytes(out)


def fp8_block(seed):
    """1 MiB of fp8 e4m3 bytes, avoiding the NaN encodings 0x7F/0xFF."""
    state = seed & MASK64
    out = bytearray(BLOCK)
    i = 0
    while i < BLOCK:
        state, z = splitmix64(state)
        # even bytes only: 0x00-0x7E, never the e4m3 NaN encodings
        out[i] = z & 0x7E
        i += 1
    return bytes(out)


def make_buffer(seed, n_bytes, kind):
    block = (f32_block(seed) if kind == "f32" else fp8_block(seed))
    return (block * (n_bytes // BLOCK + 1))[:n_bytes]


def write(workdir, name, data):
    path = os.path.join(workdir, name)
    with open(path, "wb") as f:
        f.write(data)
    return {"file": name, "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def seed_for(t, name):
    return (SEED_BASE + zlib.crc32(("%d:%s" % (t, name)).encode())) & MASK64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("tokens", type=int, choices=[16, 256])
    ap.add_argument("--spec", default="spec.json")
    ap.add_argument("--hsaco", default="kernel.hsaco")
    args = ap.parse_args()
    t = args.tokens
    blocks = t // 16

    os.makedirs(args.workdir, exist_ok=True)
    manifest = {
        "shape": "partial-t%d" % t,
        "kernel": "g_ink_attention_flash2_partial_rdna4",
        "launch": {"tokens": t, "layer": 0, "sliding": 0, "context": t,
                   "pool": t, "grid": [t // 4, 8, 1], "block": [96, 1, 1]},
        "files": [],
    }

    # crafted buffers
    info = b"".join(struct.pack("<4i", 0, i, 1, 0) for i in range(t))
    tiles = bytearray(struct.pack("<%di" % t, *([0] * t)))
    struct.pack_into("<i", tiles, (t // 2) * 4, blocks)  # listed_count
    for b in range(4 * blocks):
        struct.pack_into("<i", tiles, (t // 2 + 1 + b) * 4, 16 * b)
    # origins: row-0 record (40 B) with map_origin = 40, then identity map
    origins = struct.pack("<5q", 0, 0, 0, 0, 40) + struct.pack(
        "<%di" % blocks, *range(blocks))
    for name, blob in (("info", info), ("tiles", bytes(tiles)),
                       ("origins", origins)):
        manifest["files"].append(write(args.workdir, name + ".raw", blob))

    # constant f32 fills
    for name, val in (("sinks", 0.0), ("gate", 1.0)):
        manifest["files"].append(
            write(args.workdir, name + ".raw",
                  struct.pack("<%df" % (t * 24 if name == "sinks" else t * 3072),
                              *([val] * (t * 24 if name == "sinks" else t * 3072)))))

    # streamed buffers
    sizes = {
        "q": t * 24 * 8 * 16 * 4,
        "r": t * 24 * 16 * 4,
        "rel_bias": 1024 * 16 * 4,
        "arena": 2 * t * 1024,
    }
    for name, n_bytes in sizes.items():
        kind = "fp8" if name == "arena" else "f32"
        manifest["files"].append(write(
            args.workdir, name + ".raw",
            make_buffer(seed_for(t, name), n_bytes, kind)))

    # spec
    argspec = [
        {"type": "index", "value": t},
        {"type": "index", "value": 0},   # layer
        {"type": "index", "value": 0},   # sliding (i32 slot, trap 11)
        {"type": "index", "value": t},   # context
        {"type": "index", "value": t},   # pool
    ]
    for name in ("q", "r", "rel_bias", "sinks", "gate", "info", "tiles",
                 "origins", "arena"):
        argspec.append({"type": "buffer", "role": "input", "file": name + ".raw"})
    argspec.append({"type": "buffer", "role": "output", "file": "out.raw",
                    "size_bytes": t * 3072 * 4, "init": 0x5A})
    spec = {
        "hsaco": args.hsaco,
        "kernel": "g_ink_attention_flash2_partial_rdna4",
        "grid": [t // 4, 8, 1],
        "block": [96, 1, 1],
        "args": argspec,
    }
    with open(os.path.join(args.workdir, args.spec), "w") as f:
        json.dump(spec, f, indent=2)
    manifest["spec"] = args.spec

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
