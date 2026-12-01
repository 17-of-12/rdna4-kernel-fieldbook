#!/usr/bin/env python3
"""Deterministic inputs (and spec.json) for the combine bridge runs.

Usage:
    python3 gen_cmb_bridge.py <workdir> <sliding:0|1>
        [--spec spec.json] [--hsaco kernel.hsaco]

Fixture: the canonical combine shape of make_cmb.py (documented seed
900256, ctx 8192, pos = 8176 + tok, all 16 rows live, C=256):

    pm     (16, 24, 256)      N(0, 1)          f32
    pl     (16, 24, 256)      exp(N(0, 1))     f32
    po     (16, 24, 256, 32, 4) N(0, 1)        f32
    sinks  (16, 24)           U(-1, 1)         f32
    gate   (16, 24, 32, 4)    N(0, 1)          f32
    info   (16, 4) i32        [0, pos+tok, 1, 0]

s_eff per token (kernel lines 23623-23630):
  sliding=0: w_low=0, nk0=8176+tok, s_need=(nk0+1+7)//8 ~ 1023 -> s_eff=256
  sliding=1: w_low=8176+tok-1023, nk0=1023, s_need=128 -> s_eff=128
so the two launches exercise the full-C loop and the production SWA shape
on the SAME bytes.

Buffer sizes from the kernel's buffer.view declarations (t=16):
    info   16*4*4 = 256 B
    pm     16*24*256*4 = 393,216 B
    pl     393,216 B
    po     16*24*256*32*4*4 = 50,331,648 B (48 MiB)
    sinks  16*24*4 = 1,536 B
    gate   16*24*32*4*4 = 786,432 B
    out    61,440 B = qv [16]x96x8xi32 at 0
                        + mv [16]x96x2xf32 at m_off = 16*3072 = 49,152

Launch: grid [16, 24, 1] (tokens x QH x 1), block [32, 1, 1] (one wave).
Args: index tokens, index sliding (the i32 launch arg, low dword of the
8-byte slot), then the seven buffers in launch order.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

T = 16
POS = 8192 - 16
SEED = 900256  # make_cmb.py convention: 900000 + C


def make_fixture():
    rng = np.random.default_rng(SEED)
    pm = rng.standard_normal((T, 24, 256)).astype(np.float32)
    pl = np.exp(rng.standard_normal((T, 24, 256))).astype(np.float32)
    po = rng.standard_normal((T, 24, 256, 32, 4)).astype(np.float32)
    sinks = rng.uniform(-1, 1, (T, 24)).astype(np.float32)
    gate = rng.standard_normal((T, 24, 32, 4)).astype(np.float32)
    info = np.zeros((T, 4), dtype=np.int32)
    info[:, 0] = 0
    info[:, 1] = POS + np.arange(T)
    info[:, 2] = 1
    return pm, pl, po, sinks, gate, info


def save(workdir, name, arr):
    data = np.ascontiguousarray(arr).tobytes()
    path = os.path.join(workdir, name)
    with open(path, "wb") as f:
        f.write(data)
    return {"file": name, "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def main():
    workdir = sys.argv[1]
    sliding = int(sys.argv[2])
    assert sliding in (0, 1)
    spec_out = "spec.json"
    hsaco = "kernel.hsaco"
    if "--spec" in sys.argv:
        spec_out = sys.argv[sys.argv.index("--spec") + 1]
    if "--hsaco" in sys.argv:
        hsaco = sys.argv[sys.argv.index("--hsaco") + 1]

    os.makedirs(workdir, exist_ok=True)
    pm, pl, po, sinks, gate, info = make_fixture()

    files = []
    files.append(("info", save(workdir, "info.raw", info)))
    files.append(("pm", save(workdir, "pm.raw", pm)))
    files.append(("pl", save(workdir, "pl.raw", pl)))
    files.append(("po", save(workdir, "po.raw", po)))
    files.append(("sinks", save(workdir, "sinks.raw", sinks)))
    files.append(("gate", save(workdir, "gate.raw", gate)))

    out_size = T * 96 * 8 * 4 + T * 96 * 2 * 4  # qv + mv (m_off = T*3072)
    assert T * 3072 == T * 96 * 8 * 4, "qv must end exactly at m_off"
    out_file = os.path.join(workdir, "out.raw")
    with open(out_file, "wb") as f:
        f.write(b"\x5A" * out_size)  # init fill; harness hipMemsets it too

    args = [
        {"type": "index", "value": T},
        {"type": "index", "value": sliding},
    ]
    for name in ("info", "pm", "pl", "po", "sinks", "gate"):
        args.append({"type": "buffer", "role": "input",
                     "file": f"{name}.raw"})
    args.append({"type": "buffer", "role": "output", "file": "out.raw",
                 "size_bytes": out_size, "init": 0x5A})

    spec = {
        "hsaco": hsaco,
        "kernel": "g_ink_attn_combine",
        "grid": [T, 24, 1],
        "block": [32, 1, 1],
        "args": args,
    }
    with open(os.path.join(workdir, spec_out), "w") as f:
        json.dump(spec, f, indent=2)

    manifest = {
        "shape": f"cmb-sliding{sliding}",
        "kernel": "g_ink_attn_combine",
        "seed": SEED,
        "pos": POS,
        "s_eff": 256 if sliding == 0 else 128,
        "grid": [T, 24, 1],
        "block": [32, 1, 1],
        "files": [x[1] for x in files],
        "spec": spec_out,
    }
    with open(os.path.join(workdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    # Fixture provenance stamp (RESULTS.md §31): the bridge workdir is a
    # fixture dir. The program it belongs to is the source .loom the given
    # HSACO was compiled from — pass --program to record it; otherwise the
    # stamp is UNKNOWN and readers refuse the dir for timing runs.
    program = None
    if "--program" in sys.argv:
        program = sys.argv[sys.argv.index("--program") + 1]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    import fixture_program as fpx
    fpx.write_stamp(workdir, program=program)
    v = fpx.read_stamp(workdir)[0]
    print(f"PROGRAM.sha256 = {v[:16]}... ({os.path.basename(program) if program else 'UNKNOWN'})")
    print(json.dumps({"shape": manifest["shape"], "s_eff": manifest["s_eff"],
                      "files": {x[1]["file"]: x[1]["sha256"][:12] for x in files}},
                     indent=2))


if __name__ == "__main__":
    main()
